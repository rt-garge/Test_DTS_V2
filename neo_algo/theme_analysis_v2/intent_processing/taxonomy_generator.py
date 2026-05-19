import pandas as pd
import logging
from typing import Dict, Any, Union, Optional, Callable, TypeVar
import uuid, time, re, json, random, threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from portkey_ai import Portkey
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception,
)  # for exponential backoff
from .config import WorkflowConfig
from neo_algo.utils.portkey_utils import get_portkey_api_key
from .portkey_config_constants import PortkeyConfigIDs
from .shared_http_client import SharedPortkeyClient

T = TypeVar('T')

class TaxonomyGeneratorv1:
    """
    Advanced taxonomy generator using Portkey's threads and messages for step-wise generation.

    This class implements a sophisticated multi-step approach:
    1. Generate main themes from intents
    2. Get feedback and review main themes
    3. Generate subthemes for each main theme
    4. Generate microthemes for each subtheme

    Uses Portkey's thread management for maintaining context across steps.
    """

    # Prompt IDs for different steps
    MAIN_THEMES_PROMPT_ID = "pp-step-wise-b10dea"
    THEMES_FEEDBACK_PROMPT_ID = "pp-main-theme-826d51"
    THEMES_REVIEW_PROMPT_ID = "pp-main-theme-a27ac6"
    SUBTHEMES_PROMPT_ID = "pp-step-wise-7c078d"
    SUBTHEMES_FEEDBACK_PROMPT_ID = "pp-subtheme-g-a97119"
    SUBTHEMES_REVIEW_PROMPT_ID = "pp-subtheme-e-703a65"
    MICROTHEMES_PROMPT_ID = "pp-step-wise-ef1a7e"

    MODEL_NAME = "gpt-4.1"
    MAX_TOKENS = 25000

    # When True, use direct chat.completions (required for Claude/non-OpenAI backends).
    # When False, use OpenAI Assistants API (Threads + Runs) — used by enrichment cycle.
    USE_DIRECT_CHAT_COMPLETIONS = True
    CLAUDE_MODEL_NAME = "claude-opus-4-6"

    PORTKEY_API_KEY = get_portkey_api_key()  # Secure: Get from environment variable
    PORTKEY_BASE_URL = "https://api.portkey.ai/v1"

    # Seed taxonomy cycle routes through Claude Opus 4.6 via this config
    PORTKEY_CONFIG_ID = PortkeyConfigIDs.CLAUDE_OPUS_TAXO_CONFIG_ID

    # Claude virtual key — used directly for chat.completions calls (S3/S5/S7)
    # Config pc-new-dt-b8d30f routes prompts.completions correctly but routes
    # chat.completions to OpenAI; this virtual key targets Claude/Azure directly.
    CLAUDE_VIRTUAL_KEY = "genie-azure-fou-e30553"

    # Original GPT virtual key — used by enrichment cycle to override back to GPT
    PORTKEY_TAXO_VIRTUAL_KEY = "workflow-pod-72c3c2"

    def __init__(self,
                 intents_file,  # Can be str or DataFrame
                 min_number: int,
                 max_number: int,
                 industry: str = "Fitness Industry",
                 intent_column: str = "intent",
                 output_file: str = "generated_taxonomy_v1.txt",
                 min_intent_frequency: int = 2,
                 max_retries: int = 3,
                 trace_id = None,
                 logger=None,
                 metadata: Optional[Dict[str, Any]] = None,
                 shared_portkey_client: Optional[SharedPortkeyClient] = None
               ):
        self.intents_file = intents_file
        self.min_number = min_number
        self.max_number = max_number
        self.industry = industry
        self.intent_column = intent_column
        self.output_file = output_file
        self.min_intent_frequency = min_intent_frequency
        self.max_retries = max_retries
        self.intents_cap = 2000

        self.logger = logger

        # Shared Portkey client management
        self.shared_portkey_client = shared_portkey_client
        self._owns_portkey_client = shared_portkey_client is None

        if self._owns_portkey_client:
            self.shared_portkey_client = SharedPortkeyClient(
                api_key=self.PORTKEY_API_KEY,
                base_url=self.PORTKEY_BASE_URL,
                config=self.PORTKEY_CONFIG_ID
            )

        self.portkey_client = self.shared_portkey_client.client

        self._trace_id = trace_id if trace_id is not None else self.generate_trace_id()
        self._taxonomy_gen_trace_id = self.generate_trace_id()
        self.metadata = metadata or {}

        # Whether to use direct chat.completions instead of Assistants API
        self.use_direct_chat_completions = self.USE_DIRECT_CHAT_COMPLETIONS
        # In-memory conversation history for direct chat completions path
        self.conversation_history = []

        # Dedicated Portkey client for direct Claude chat.completions calls (S3/S5/S7).
        # Created with ONLY virtual_key — no config — so the config on portkey_client
        # cannot override the routing. Initialised lazily via _get_claude_chat_client().
        self._claude_chat_client = None

        # Data storage
        self.intents_df = None
        self.filtered_intents = None
        self.thread_id = None
        self.assistant_id = None
        self.main_themes = None
        self.reviewed_themes = None
        self.subthemes = None
        self.microthemes = None
        self.final_taxonomy = None

    def __getstate__(self):
        """Handle pickling by excluding non-picklable objects."""
        state = self.__dict__.copy()
        state['portkey_client'] = None
        state['shared_portkey_client'] = None
        return state

    def __setstate__(self, state):
        """Handle unpickling by recreating Portkey client."""
        self.__dict__.update(state)
        if self._owns_portkey_client:
            self.shared_portkey_client = SharedPortkeyClient(
                api_key=self.PORTKEY_API_KEY,
                base_url=self.PORTKEY_BASE_URL,
                config=self.PORTKEY_CONFIG_ID
            )
            self.portkey_client = self.shared_portkey_client.client

    def _call_with_timeout(
        self,
        func: Callable[[], T],
        timeout_seconds: float = 120.0,
        operation_name: str = "LLM call"
    ) -> T:
        """Execute a synchronous function with a timeout.

        Uses threading.Thread directly instead of ThreadPoolExecutor to avoid
        'cannot schedule new futures after interpreter shutdown' errors that occur
        on Python 3.14 when this is called from inside another executor thread
        (e.g. the seed-generation loop runs in a ThreadPoolExecutor worker).
        """
        result_container: list = [None]
        exc_container: list = [None]

        def _wrapper():
            try:
                result_container[0] = func()
            except Exception as exc:
                exc_container[0] = exc

        t = threading.Thread(target=_wrapper, daemon=True)
        t.start()
        t.join(timeout=timeout_seconds)

        if t.is_alive():
            self.logger.error(
                f"TIMEOUT: {operation_name} did not complete within {timeout_seconds}s."
            )
            raise TimeoutError(
                f"{operation_name} timed out after {timeout_seconds}s."
            )

        if exc_container[0] is not None:
            raise exc_container[0]

        return result_container[0]

    def _extract_rendered_message_text(self, prompt_render_response) -> str:
        """Extract the first rendered message text from a Portkey prompt render response."""
        try:
            return prompt_render_response.data.messages[0].content[0]['text']
        except (TypeError, KeyError):
            pass
        try:
            messages_data = prompt_render_response.data.messages
            if hasattr(messages_data, '__iter__') and not isinstance(messages_data, (str, bytes, dict)):
                messages_list = list(messages_data)
                if messages_list:
                    content_data = messages_list[0].content
                    if hasattr(content_data, '__iter__') and not isinstance(content_data, (str, bytes, dict)):
                        content_list = list(content_data)
                        if content_list:
                            return content_list[0]['text']
                        return str(content_data)
                    return content_data[0]['text']
                return ""
            return messages_data[0].content[0]['text']
        except Exception as e:
            raise Exception(f"Could not extract rendered prompt content: {e}")

    def _extract_all_rendered_messages(self, prompt_render_response) -> list:
        """Extract all rendered messages as a list of {role, content} dicts."""
        result = []
        try:
            messages_data = prompt_render_response.data.messages
            if hasattr(messages_data, '__iter__') and not isinstance(messages_data, (str, bytes, dict)):
                messages_list = list(messages_data)
            else:
                messages_list = messages_data
            for msg in messages_list:
                try:
                    role = msg.role
                    content_data = msg.content
                    if hasattr(content_data, '__iter__') and not isinstance(content_data, (str, bytes, dict)):
                        content_list = list(content_data)
                        text = content_list[0]['text'] if content_list and isinstance(content_list[0], dict) else str(content_list[0]) if content_list else ""
                    elif isinstance(content_data, list):
                        text = content_data[0]['text'] if content_data and isinstance(content_data[0], dict) else str(content_data)
                    else:
                        text = str(content_data)
                    result.append({"role": role, "content": text})
                except Exception:
                    pass
        except Exception:
            pass
        return result

    def _get_prompt_client(self) -> Portkey:
        """Return the right Portkey client for prompts.completions calls.

        Seed taxonomy (use_direct_chat_completions=True): uses the dedicated Claude
        client (virtual_key=CLAUDE_VIRTUAL_KEY) so genie-azure-fou-e30553 is used,
        overriding any virtual key embedded in the Portkey prompt template.

        Enrichment (use_direct_chat_completions=False): uses portkey_client as-is
        (GPT virtual key), so enrichment prompts route to GPT as expected.
        """
        if self.use_direct_chat_completions:
            return self._get_claude_chat_client()
        return self.portkey_client

    def _get_claude_chat_client(self) -> Portkey:
        """Return a dedicated sync Portkey client for direct Claude chat.completions calls.

        This client is initialised with ONLY the Claude virtual key — no config.
        Using with_options() on portkey_client (which carries a config) causes the
        config to win over any virtual_key override, routing requests to the wrong
        backend. A fresh client with no config avoids that entirely.
        """
        if self._claude_chat_client is None:
            self._claude_chat_client = Portkey(
                api_key=self.PORTKEY_API_KEY,
                base_url=self.PORTKEY_BASE_URL,
                virtual_key=self.CLAUDE_VIRTUAL_KEY,
            )
        return self._claude_chat_client

    def load_and_filter_intents(self) -> str:
        """Load intents data and filter based on frequency."""
        self.logger.info(f"Loading intents data from: {self.intents_file}")

        if isinstance(self.intents_file, str):
            try:
                self.intents_df = pd.read_csv(
                    self.intents_file,
                    parse_dates=False,
                    na_values=["", "NA", "N/A", "NULL", "null", "en", "En", "EN", "es", "Es", "ES"],
                    dtype=str,
                    on_bad_lines='skip'
                )
                self.logger.info(f"Loaded from file: {self.intents_file}")
            except FileNotFoundError:
                raise FileNotFoundError(f"Intents file not found: {self.intents_file}")
        elif hasattr(self.intents_file, 'columns'):
            self.intents_df = self.intents_file
            self.logger.info(f"Using provided DataFrame with shape: {self.intents_df.shape}")
        else:
            raise ValueError(f"intents_file must be a file path string or DataFrame, got: {type(self.intents_file)}")

        if self.intent_column not in self.intents_df.columns:
            raise ValueError(f"Column '{self.intent_column}' not found in intents data. Available columns: {self.intents_df.columns}")

        self.logger.info(f"Loaded {self.intents_df.shape[0]} intent records")

        if "industry_relevant" in self.intents_df.columns:
            self.intents_df = self.intents_df[self.intents_df["industry_relevant"] == True]

        unique_values = self.intents_df[self.intent_column].dropna().unique()

        if len(unique_values) > self.intents_cap:
            self.logger.warning(f"Intents cap reached. Randomly selecting {self.intents_cap} intents")
            unique_values = random.sample(list(unique_values), self.intents_cap)

        comma_separated = ", ".join(map(str, unique_values))
        self.filtered_intents = comma_separated
        self.logger.info(f"Filtered to {len(unique_values)} intents")

        return self.filtered_intents

    @staticmethod
    def generate_trace_id() -> str:
        return str(uuid.uuid4())

    def _create_new_run(self, current_run_id: str) -> str:
        try:
            combined_metadata = {
                "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
                "_dts_trace_id": self._trace_id,
                **self.metadata
            }

            self.portkey_client.with_options(
                metadata=combined_metadata
            ).beta.threads.runs.cancel(
                thread_id=self.thread_id,
                run_id=current_run_id
            )
            self.logger.info(f"Cancelled current run: {current_run_id}")
            time.sleep(5)

        except Exception as cancel_error:
            self.logger.warning(f"Could not cancel current run: {cancel_error}")

        combined_metadata = {
            "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
            "_dts_trace_id": self._trace_id,
            **self.metadata
        }

        new_run = self.portkey_client.with_options(
            metadata=combined_metadata
        ).beta.threads.runs.create(
            thread_id=self.thread_id,
            assistant_id=self.assistant_id,
            model=self.MODEL_NAME,
            max_prompt_tokens=self.MAX_TOKENS,
            response_format={"type": "json_object"}
        )
        return new_run.id

    def _efficient_poll_run_completion(self, run_id: str, max_recreate_attempts: int = 3) -> str:
        """Robust polling for run completion (Assistants API path only)."""
        config = WorkflowConfig.load_from_env()
        poll_interval = config.polling_initial_interval
        max_interval = config.polling_max_interval
        max_poll_time = config.polling_max_time
        start_time = time.time()

        self.logger.info(f"Starting polling for run {run_id} with {max_poll_time}s timeout")

        success_statuses = {"completed"}
        failed_recreate_attempts = recreate_attempts = 0
        current_run_id = run_id

        while time.time() - start_time < max_poll_time:
            try:
                combined_metadata = {
                    "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
                    "_dts_trace_id": self._trace_id,
                    **self.metadata
                }

                run_status = self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.runs.retrieve(
                    thread_id=self.thread_id,
                    run_id=current_run_id
                )

                status = run_status.status
                elapsed_time = time.time() - start_time
                self.logger.debug(f"Run {current_run_id} status: {status} (elapsed: {elapsed_time:.1f}s)")

                if status in success_statuses:
                    self.logger.info(f"Run {current_run_id} completed successfully in {elapsed_time:.1f}s")
                    return status

                elif status == "failed":
                    error_msg = f"Run {current_run_id} failed"
                    if hasattr(run_status, 'last_error') and run_status.last_error:
                        error_code = getattr(run_status.last_error, 'code', 'unknown')
                        error_message = getattr(run_status.last_error, 'message', 'No details')
                        error_msg = f"Run {current_run_id} failed with error {error_code}: {error_message}"
                    self.logger.error(f"{error_msg}")
                    if failed_recreate_attempts < max_recreate_attempts:
                        failed_recreate_attempts += 1
                        self.logger.info(f"Recreating run due to failure (attempt {failed_recreate_attempts}/{max_recreate_attempts})")
                        try:
                            current_run_id = self._create_new_run(current_run_id)
                            self.logger.info(f"New run created: {current_run_id}")
                            poll_interval = config.polling_initial_interval
                            continue
                        except Exception as recreate_error:
                            self.logger.error(f"Failed to recreate run: {recreate_error}")
                            raise Exception(f"Failed to recreate run after failure: {recreate_error}")

                elif status == "cancelled":
                    self.logger.error("Run was cancelled")
                    raise Exception("Run was cancelled")

                elif status == "expired":
                    self.logger.error("Run expired before completion")
                    raise Exception("Run expired before completion")

                elif hasattr(run_status, 'incomplete_details') and run_status.incomplete_details:
                    reason = getattr(run_status.incomplete_details, 'reason', 'unknown')
                    self.logger.warning(f"Run incomplete due to: {reason}")
                    if reason in ["max_completion_tokens", "max_prompt_tokens"]:
                        if recreate_attempts < max_recreate_attempts:
                            recreate_attempts += 1
                            self.logger.info(f"Recreating run due to {reason} (attempt {recreate_attempts}/{max_recreate_attempts})")
                            try:
                                current_run_id = self._create_new_run(current_run_id)
                                self.logger.info(f"New run created: {current_run_id}")
                                poll_interval = config.polling_initial_interval
                                continue
                            except Exception as recreate_error:
                                self.logger.error(f"Failed to recreate run: {recreate_error}")
                                raise Exception(f"Failed to recreate run after {reason}: {recreate_error}")
                        else:
                            raise Exception(f"Run incomplete after {max_recreate_attempts} recreation attempts: {reason}")
                    else:
                        self.logger.warning(f"Run incomplete for reason: {reason}")

                elif status == "requires_action":
                    if hasattr(run_status, 'required_action') and run_status.required_action:
                        action_type = getattr(run_status.required_action, 'type', 'unknown')
                        raise Exception(f"Run requires action ({action_type}) - not implemented")
                    else:
                        raise Exception("Run requires action but no details available")

                elif status in {"queued", "in_progress", "cancelling"}:
                    self.logger.info(f"Run status: {status} - continuing to poll...")

                else:
                    self.logger.warning(f"Unknown run status: {status} - continuing to poll...")

                time.sleep(poll_interval)
                poll_interval = min(poll_interval * 1.5, max_interval)

            except Exception as e:
                if "Run failed" in str(e) or "cancelled" in str(e) or "expired" in str(e) or "requires action" in str(e):
                    raise
                self.logger.warning(f"Error during polling (will retry): {str(e)}")
                time.sleep(poll_interval)
                poll_interval = min(poll_interval * 1.5, max_interval)

        elapsed_time = time.time() - start_time
        raise TimeoutError(f"Run polling timed out after {elapsed_time:.1f} seconds. Max time: {max_poll_time}s")

    def _parse_json_response(self, content: Union[str, Dict], fallback_key: str = "result"):
        """Optimized JSON parsing with robust error handling."""
        def clean_content(text: str) -> str:
            if not isinstance(text, str):
                return str(text)
            text = re.sub(r'```(?:json)?\s*', '', text)
            text = re.sub(r'\s*```', '', text)
            return text.strip()

        def extract_outermost_json(text: str) -> str:
            """Extract outermost JSON object or array using brace-counting."""
            for start_char, end_char in [('{', '}'), ('[', ']')]:
                start = text.find(start_char)
                if start == -1:
                    continue
                depth = 0
                in_string = False
                escape_next = False
                for i, ch in enumerate(text[start:], start):
                    if escape_next:
                        escape_next = False
                        continue
                    if ch == '\\' and in_string:
                        escape_next = True
                        continue
                    if ch == '"':
                        in_string = not in_string
                        continue
                    if in_string:
                        continue
                    if ch == start_char:
                        depth += 1
                    elif ch == end_char:
                        depth -= 1
                        if depth == 0:
                            return text[start:i + 1]
            return text

        try:
            if isinstance(content, dict):
                return content.get(fallback_key, content)

            cleaned_content = clean_content(content)

            try:
                parsed = json.loads(cleaned_content)
                return parsed.get(fallback_key, parsed) if isinstance(parsed, dict) else parsed

            except json.JSONDecodeError:
                # Fallback: extract outermost JSON structure using brace counting
                extracted = extract_outermost_json(cleaned_content)
                parsed = json.loads(extracted)
                return parsed.get(fallback_key, parsed) if isinstance(parsed, dict) else parsed

        except Exception as e:
            self.logger.error(f"Failed to parse JSON: {str(e)}. Content preview: {str(content)[:300]}")
            return content

    def _check_and_cancel_active_runs(self) -> None:
        """Check for active runs on the thread and cancel them if needed."""
        try:
            combined_metadata = {
                "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
                "_dts_trace_id": self._trace_id,
                **self.metadata
            }

            runs = self.portkey_client.with_options(
                metadata=combined_metadata
            ).beta.threads.runs.list(thread_id=self.thread_id)

            active_statuses = {"queued", "in_progress", "requires_action"}
            for run in runs.data:
                if run.status in active_statuses:
                    self.logger.warning(f"Found active run {run.id} with status {run.status}, cancelling...")
                    try:
                        combined_metadata = {
                            "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
                            "_dts_trace_id": self._trace_id,
                            **self.metadata
                        }
                        self.portkey_client.with_options(
                            metadata=combined_metadata
                        ).beta.threads.runs.cancel(
                            thread_id=self.thread_id,
                            run_id=run.id
                        )
                        self.logger.info(f"Cancelled active run: {run.id}")
                        time.sleep(5)
                    except Exception as cancel_error:
                        self.logger.warning(f"Could not cancel run {run.id}: {cancel_error}")

        except Exception as e:
            self.logger.warning(f"Error checking for active runs: {e}")

    def create_taxonomy_thread(self) -> str:
        """Create a new thread for taxonomy generation (Assistants API path only)."""
        if self.use_direct_chat_completions:
            self.logger.info("Direct chat completions mode — skipping thread creation")
            self.thread_id = "direct-chat"
            return self.thread_id

        self.logger.info("\n STEP 1: Creating new taxonomy generation thread...")
        try:
            combined_metadata = {
                "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
                "_dts_trace_id": self._trace_id,
                **self.metadata
            }
            thread_response = self.portkey_client.with_options(
                metadata=combined_metadata
            ).beta.threads.create()
            self.thread_id = thread_response.id
            self.logger.info(f"Created thread with ID: {self.thread_id}")
            return self.thread_id
        except Exception as e:
            self.logger.error(f"Failed to create thread: {str(e)}")
            raise

    def create_assistant(self) -> str:
        """Create a new assistant for taxonomy generation (Assistants API path only)."""
        if self.use_direct_chat_completions:
            self.logger.info("Direct chat completions mode — skipping assistant creation")
            self.assistant_id = "direct-chat"
            return self.assistant_id

        self.logger.info("\n STEP 2: Creating new assistant...")
        try:
            combined_metadata = {
                "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
                "_dts_trace_id": self._trace_id,
                **self.metadata
            }
            assistant_response = self.portkey_client.with_options(
                metadata=combined_metadata
            ).beta.assistants.create(
                instructions="",
                name="Taxo Generator",
                model=self.MODEL_NAME,
                response_format={"type": "json_object"},
                temperature=0.0
            )
            self.assistant_id = assistant_response.id
            self.logger.info(f"Created assistant with ID: {self.assistant_id}")
            return self.assistant_id
        except Exception as e:
            self.logger.error(f"Failed to create assistant: {str(e)}")
            raise

    @retry(
        wait=wait_random_exponential(multiplier=1, min=4, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception(Exception),
        before_sleep=lambda retry_state: print(f"Step retry attempt {retry_state.attempt_number} after error...")
    )
    def generate_main_themes(self) -> Dict[str, Any]:
        """Step 3: Generate main themes from intents."""
        self.logger.info("\n STEP 3: Generating main themes...")

        if self.thread_id is None:
            raise ValueError("Thread not created. Call create_taxonomy_thread() first.")

        try:
            combined_metadata = {
                "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
                "_dts_trace_id": self._trace_id,
                **self.metadata
            }

            # Render prompt template
            prompt_render_response = self.portkey_client.with_options(
                metadata=combined_metadata
            ).prompts.render(
                prompt_id=self.MAIN_THEMES_PROMPT_ID,
                variables={
                    "industry": self.industry,
                    "intent_list": self.filtered_intents,
                    "min_number": self.min_number,
                    "max_number": self.max_number
                }
            )
            self.logger.info("Main theme prompt render completed")

            if self.use_direct_chat_completions:
                # Build conversation from all rendered messages (preserves system prompt)
                rendered_msgs = self._extract_all_rendered_messages(prompt_render_response)
                if not rendered_msgs:
                    # Fallback: single user message
                    text = self._extract_rendered_message_text(prompt_render_response)
                    rendered_msgs = [{"role": "user", "content": text}]
                self.conversation_history = rendered_msgs

                self.logger.info(f"S3 calling chat.completions with {len(self.conversation_history)} messages")
                response = self._call_with_timeout(
                    lambda: self._get_claude_chat_client().with_options(
                        metadata=combined_metadata
                    ).chat.completions.create(
                        model=self.CLAUDE_MODEL_NAME,
                        messages=self.conversation_history,
                        max_tokens=self.MAX_TOKENS
                    ),
                    timeout_seconds=300.0,
                    operation_name="S3 main themes generation"
                )
                main_themes_content = response.choices[0].message.content
                self.conversation_history.append({"role": "assistant", "content": main_themes_content})

            else:
                # Assistants API path
                rendered_messages = self._extract_rendered_message_text(prompt_render_response)

                _ = self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.messages.create(
                    thread_id=self.thread_id,
                    role="user",
                    content=rendered_messages
                )

                self._check_and_cancel_active_runs()

                run_response = self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.runs.create(
                    thread_id=self.thread_id,
                    assistant_id=self.assistant_id,
                    model=self.MODEL_NAME,
                    max_prompt_tokens=self.MAX_TOKENS,
                    response_format={"type": "json_object"}
                )
                self._efficient_poll_run_completion(run_response.id)

                messages = self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.messages.list(thread_id=self.thread_id)
                latest_message = messages.data[0]
                try:
                    main_themes_content = latest_message.content[0].text.value
                except Exception:
                    main_themes_content = latest_message.content[0].text["value"]

            self.logger.info(f"main_themes_content: {main_themes_content}, type: {type(main_themes_content)}")
            self.main_themes = self._parse_json_response(main_themes_content, "result")
            self.logger.info(f"Generated main themes successfully")
            return {
                "main_themes": self.main_themes,
                "raw_response": main_themes_content
            }

        except Exception as e:
            self.logger.error(f"Failed to generate main themes: {str(e)}")
            raise

    @retry(
        wait=wait_random_exponential(multiplier=1, min=4, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception(Exception)
    )
    def get_themes_feedback_and_review(self) -> Dict[str, Any]:
        """Step 4: Get feedback on main themes and generate reviewed themes."""
        self.logger.info("\nSTEP 4: Getting feedback and reviewing main themes...")

        if self.main_themes is None:
            raise ValueError("Main themes not generated. Call generate_main_themes() first.")
        combined_metadata = {
            "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
            "_dts_trace_id": self._trace_id,
            **self.metadata
        }
        try:
            # Step 4a: Get feedback (stateless — works for both Claude and GPT)
            self.logger.info("Getting main theme feedback (with 200s timeout)...")
            feedback_completion = self._call_with_timeout(
                lambda: self._get_prompt_client().with_options(
                    metadata=combined_metadata
                ).prompts.completions.create(
                    prompt_id=self.THEMES_FEEDBACK_PROMPT_ID,
                    variables={
                        "domain": self.industry,
                        "draft_taxonomy": json.dumps(self.main_themes, indent=2)
                    }
                ),
                timeout_seconds=200.0,
                operation_name="Main theme feedback generation"
            )
            feedback_content = feedback_completion["choices"][0].message.content
            self.logger.info(f"Main theme feedback received: {feedback_content}")

            # Step 4b: Generate reviewed themes (stateless)
            self.logger.info("Generating reviewed main themes (with 200s timeout)...")
            review_completion = self._call_with_timeout(
                lambda: self._get_prompt_client().with_options(
                    metadata=combined_metadata
                ).prompts.completions.create(
                    prompt_id=self.THEMES_REVIEW_PROMPT_ID,
                    variables={
                        "domain": self.industry,
                        "draft_taxonomy": json.dumps(self.main_themes, indent=2),
                        "feedback": feedback_content
                    }
                ),
                timeout_seconds=200.0,
                operation_name="Main theme review generation"
            )
            reviewed_themes_content = review_completion["choices"][0].message.content
            self.logger.info(f"Main theme reviewed: {reviewed_themes_content}")

            try:
                self.reviewed_themes = json.loads(reviewed_themes_content)
            except json.JSONDecodeError:
                self.reviewed_themes = {"raw_themes": reviewed_themes_content}

            self.logger.info(f"Reviewed and refined main themes")

            # Update conversation state with reviewed content
            if self.use_direct_chat_completions:
                # Replace last assistant message in history with the reviewed version
                if self.conversation_history and self.conversation_history[-1]["role"] == "assistant":
                    self.conversation_history[-1]["content"] = reviewed_themes_content
                else:
                    self.conversation_history.append({"role": "assistant", "content": reviewed_themes_content})
            else:
                # Assistants API: replace last thread message with reviewed content
                messages = self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.messages.list(thread_id=self.thread_id)
                if messages.data:
                    last_message_role = messages.data[0].role == "assistant"
                    last_message_id = messages.data[0].id
                    if last_message_role:
                        self.portkey_client.with_options(
                            metadata=combined_metadata
                        ).beta.threads.messages.delete(
                            thread_id=self.thread_id,
                            message_id=last_message_id
                        )
                self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.messages.create(
                    thread_id=self.thread_id,
                    role="assistant",
                    content=reviewed_themes_content
                )

            return {
                "feedback": feedback_content,
                "reviewed_themes": self.reviewed_themes,
                "raw_response": reviewed_themes_content
            }

        except Exception as e:
            self.logger.error(f"Failed to get feedback and review themes: {str(e)}")
            raise

    @retry(
        wait=wait_random_exponential(multiplier=1, min=4, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception(Exception)
    )
    def generate_subthemes(self) -> Dict[str, Any]:
        """Step 5: Generate subthemes for each main theme."""
        self.logger.info("\n STEP 5: Generating subthemes...")

        if self.reviewed_themes is None:
            raise ValueError("Reviewed themes not available. Call get_themes_feedback_and_review() first.")
        combined_metadata = {
            "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
            "_dts_trace_id": self._trace_id,
            **self.metadata
        }
        try:
            # Render subthemes prompt
            subthemes_prompt_response = self.portkey_client.with_options(
                metadata=combined_metadata
            ).prompts.render(
                prompt_id=self.SUBTHEMES_PROMPT_ID,
                variables={}
            )
            self.logger.info("Subtheme prompt rendered")

            if self.use_direct_chat_completions:
                # Extract the next user turn from the rendered prompt
                rendered_msgs = self._extract_all_rendered_messages(subthemes_prompt_response)
                # Take the last user message from the rendered prompt as the next turn
                user_msg_content = None
                for msg in reversed(rendered_msgs):
                    if msg["role"] == "user":
                        user_msg_content = msg["content"]
                        break
                if not user_msg_content:
                    user_msg_content = self._extract_rendered_message_text(subthemes_prompt_response)

                self.conversation_history.append({"role": "user", "content": user_msg_content})

                self.logger.info(f"S5 calling chat.completions with {len(self.conversation_history)} messages")
                response = self._call_with_timeout(
                    lambda: self._get_claude_chat_client().with_options(
                        metadata=combined_metadata
                    ).chat.completions.create(
                        model=self.CLAUDE_MODEL_NAME,
                        messages=self.conversation_history,
                        max_tokens=self.MAX_TOKENS
                    ),
                    timeout_seconds=300.0,
                    operation_name="S5 subthemes generation"
                )
                subthemes_content = response.choices[0].message.content
                self.conversation_history.append({"role": "assistant", "content": subthemes_content})

            else:
                # Assistants API path
                subthemes_content_text = self._extract_rendered_message_text(subthemes_prompt_response)
                self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.messages.create(
                    thread_id=self.thread_id,
                    role="user",
                    content=subthemes_content_text
                )
                self._check_and_cancel_active_runs()
                run_response = self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.runs.create(
                    thread_id=self.thread_id,
                    assistant_id=self.assistant_id,
                    model=self.MODEL_NAME,
                    max_prompt_tokens=self.MAX_TOKENS,
                    response_format={"type": "json_object"}
                )
                self._efficient_poll_run_completion(run_response.id)
                messages = self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.messages.list(thread_id=self.thread_id)
                latest_message = messages.data[0]
                try:
                    subthemes_content = latest_message.content[0].text.value
                except Exception:
                    subthemes_content = latest_message.content[0].text["value"]

            self.logger.info(f"Sub theme generated: {subthemes_content}")
            self.subthemes = self._parse_json_response(subthemes_content, "result")
            self.logger.info(f"Generated subthemes across main themes")

            return {
                "subthemes": self.subthemes,
                "raw_response": subthemes_content
            }

        except Exception as e:
            self.logger.error(f"Failed to generate subthemes: {str(e)}")
            raise


    @retry(
        wait=wait_random_exponential(multiplier=1, min=4, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception(Exception)
    )
    def get_subthemes_feedback_and_review(self) -> Dict[str, Any]:
        """Step 6: Get feedback on subthemes and generate reviewed subthemes."""
        self.logger.info("\n STEP 6: Getting feedback and reviewing subthemes...")

        if self.subthemes is None:
            raise ValueError("Subthemes not generated. Call generate_subthemes() first.")
        combined_metadata = {
            "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
            "_dts_trace_id": self._trace_id,
            **self.metadata
        }
        try:
            # Step 6a: Get subtheme feedback (stateless)
            self.logger.info("Getting subtheme feedback (with 120s timeout)...")
            feedback_completion = self._call_with_timeout(
                lambda: self._get_prompt_client().with_options(
                    metadata=combined_metadata
                ).prompts.completions.create(
                    prompt_id=self.SUBTHEMES_FEEDBACK_PROMPT_ID,
                    variables={
                        "industry": self.industry,
                        "main_themes_with_subthemes_input": json.dumps(self.subthemes, indent=2)
                    }
                ),
                timeout_seconds=300.0,
                operation_name="Subtheme feedback generation"
            )
            feedback_content = feedback_completion["choices"][0].message.content
            self.logger.info(f"Sub theme feedback content: {feedback_content}")

            # Step 6b: Review subthemes (stateless)
            self.logger.info("Generating reviewed subthemes (with 120s timeout)...")
            review_completion = self._call_with_timeout(
                lambda: self._get_prompt_client().with_options(
                    metadata=combined_metadata
                ).prompts.completions.create(
                    prompt_id=self.SUBTHEMES_REVIEW_PROMPT_ID,
                    variables={
                        "domain": self.industry,
                        "draft_taxonomy": json.dumps(self.subthemes, indent=2),
                        "feedback": feedback_content
                    }
                ),
                timeout_seconds=300.0,
                operation_name="Subtheme review generation"
            )
            reviewed_subthemes_content = review_completion["choices"][0].message.content
            self.logger.info(f"Sub theme reviewed content: {reviewed_subthemes_content}")

            try:
                self.reviewed_subthemes = json.loads(reviewed_subthemes_content)
            except json.JSONDecodeError:
                self.reviewed_subthemes = {"raw_subthemes": reviewed_subthemes_content}

            self.logger.info("Reviewed and refined subthemes")

            # Update conversation state with reviewed content
            if self.use_direct_chat_completions:
                if self.conversation_history and self.conversation_history[-1]["role"] == "assistant":
                    self.conversation_history[-1]["content"] = reviewed_subthemes_content
                else:
                    self.conversation_history.append({"role": "assistant", "content": reviewed_subthemes_content})
            else:
                # Assistants API: replace last thread message with reviewed content
                messages = self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.messages.list(thread_id=self.thread_id)
                if messages.data:
                    last_message_role = messages.data[0].role == "assistant"
                    last_message_id = messages.data[0].id
                    if last_message_role:
                        self.portkey_client.with_options(
                            metadata=combined_metadata
                        ).beta.threads.messages.delete(
                            thread_id=self.thread_id,
                            message_id=last_message_id
                        )
                self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.messages.create(
                    thread_id=self.thread_id,
                    role="assistant",
                    content=reviewed_subthemes_content
                )

            return {
                "feedback": feedback_content,
                "reviewed_subthemes": self.reviewed_subthemes,
                "raw_response": reviewed_subthemes_content
            }

        except Exception as e:
            self.logger.error(f"Failed to get feedback and review subthemes: {str(e)}")
            raise


    @retry(
        wait=wait_random_exponential(multiplier=1, min=4, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception(Exception)
    )
    def generate_microthemes(self) -> Dict[str, Any]:
        """Step 7: Generate microthemes for each subtheme."""
        self.logger.info("\n STEP 7: Generating microthemes...")

        if self.subthemes is None:
            raise ValueError("Subthemes not available. Call generate_subthemes() first.")
        combined_metadata = {
            "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
            "_dts_trace_id": self._trace_id,
            **self.metadata
        }
        try:
            # Render microthemes prompt
            microthemes_prompt_response = self.portkey_client.with_options(
                metadata=combined_metadata
            ).prompts.render(
                prompt_id=self.MICROTHEMES_PROMPT_ID,
                variables={}
            )
            self.logger.info("Microtheme prompt rendered")

            if self.use_direct_chat_completions:
                # Extract the next user turn from the rendered prompt
                rendered_msgs = self._extract_all_rendered_messages(microthemes_prompt_response)
                user_msg_content = None
                for msg in reversed(rendered_msgs):
                    if msg["role"] == "user":
                        user_msg_content = msg["content"]
                        break
                if not user_msg_content:
                    user_msg_content = self._extract_rendered_message_text(microthemes_prompt_response)

                self.conversation_history.append({"role": "user", "content": user_msg_content})

                self.logger.info(f"S7 calling chat.completions with {len(self.conversation_history)} messages")
                response = self._call_with_timeout(
                    lambda: self._get_claude_chat_client().with_options(
                        metadata=combined_metadata
                    ).chat.completions.create(
                        model=self.CLAUDE_MODEL_NAME,
                        messages=self.conversation_history,
                        max_tokens=self.MAX_TOKENS
                    ),
                    timeout_seconds=600.0,
                    operation_name="S7 microthemes generation"
                )
                microthemes_content = response.choices[0].message.content
                self.conversation_history.append({"role": "assistant", "content": microthemes_content})

            else:
                # Assistants API path
                microthemes_content_text = self._extract_rendered_message_text(microthemes_prompt_response)
                self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.messages.create(
                    thread_id=self.thread_id,
                    role="user",
                    content=microthemes_content_text
                )
                self._check_and_cancel_active_runs()
                run_response = self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.runs.create(
                    thread_id=self.thread_id,
                    assistant_id=self.assistant_id,
                    model=self.MODEL_NAME,
                    max_prompt_tokens=self.MAX_TOKENS,
                )
                self._efficient_poll_run_completion(run_response.id)
                messages = self.portkey_client.with_options(
                    metadata=combined_metadata
                ).beta.threads.messages.list(thread_id=self.thread_id)
                latest_message = messages.data[0]
                try:
                    microthemes_content = latest_message.content[0].text.value
                except Exception:
                    microthemes_content = latest_message.content[0].text["value"]

            self.logger.info(f"Microthemes generated: {microthemes_content}")
            self.microthemes = self._parse_json_response(microthemes_content, "result")
            self.logger.info(f"Generated microthemes across subthemes")

            return {
                "microthemes": self.microthemes,
                "raw_response": microthemes_content
            }

        except Exception as e:
            self.logger.error(f"Failed to generate microthemes: {str(e)}")
            raise

    def consolidate_final_taxonomy(self) -> Dict[str, Any]:
        """Consolidate all generated components into final taxonomy structure."""
        self.logger.info("\nConsolidating final taxonomy...")

        if self.microthemes is None:
            raise ValueError("Microthemes not available. Complete all generation steps first.")

        self.final_taxonomy = {
            "industry": self.industry,
            "generation_metadata": {
                "total_intents_processed": len(self.filtered_intents.split(", ")),
                "generation_timestamp": time.time(),
                "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id
            },
            "themes": self.microthemes,
            "generation_steps": {
                "main_themes": self.main_themes,
                "reviewed_themes": self.reviewed_themes,
                "subthemes": self.subthemes,
                "microthemes": self.microthemes
            }
        }

        return self.final_taxonomy

    def cleanup(self):
        """Cleanup resources including shared Portkey client."""
        if self._owns_portkey_client and self.shared_portkey_client:
            try:
                self.shared_portkey_client.close()
                self.logger.info("Shared Portkey client closed successfully")
            except Exception as e:
                self.logger.warning(f"Error closing shared Portkey client: {e}")

    def save_taxonomy(self, output_file: Optional[str] = None) -> None:
        """Save the final taxonomy to file."""
        if self.final_taxonomy is None:
            raise ValueError("No final taxonomy to save. Call consolidate_final_taxonomy() first.")

        save_path = output_file or self.output_file

        with open(save_path, 'w', encoding='utf-8') as file:
            json.dump(self.final_taxonomy, file, indent=2, ensure_ascii=False)

        self.logger.info(f"Taxonomy saved to: {save_path}")

    def cleanup_resources(self) -> None:
        """Cleanup resources used in the taxonomy generation process."""
        self.logger.info("\nCleaning up resources...")

        if self.use_direct_chat_completions:
            self.logger.info("Direct chat completions mode — no thread/assistant to clean up")
            return

        combined_metadata = {
            "_taxonomy_gen_trace_id": self._taxonomy_gen_trace_id,
            "_dts_trace_id": self._trace_id,
            **self.metadata
        }
        if self.thread_id:
            self.portkey_client.with_options(
                metadata=combined_metadata
            ).beta.threads.delete(thread_id=self.thread_id)
            self.logger.info("Thread deleted")

        if self.assistant_id:
            self.portkey_client.with_options(
                metadata=combined_metadata
            ).beta.assistants.delete(assistant_id=self.assistant_id)
            self.logger.info("Assistant deleted")


    async def run_complete_taxonomy_pipeline(self, output_file: Optional[str] = None) -> Dict[str, Any]:
        """Run the complete step-wise taxonomy generation pipeline."""
        self.logger.info("Starting step-wise taxonomy generation pipeline...")

        try:
            self.load_and_filter_intents()
            self.create_taxonomy_thread()
            self.create_assistant()
            self.generate_main_themes()
            self.get_themes_feedback_and_review()
            self.generate_subthemes()
            self.get_subthemes_feedback_and_review()
            self.generate_microthemes()
            self.consolidate_final_taxonomy()
            self.save_taxonomy(output_file)
            self.cleanup_resources()

            self.logger.info("Step-wise taxonomy generation pipeline completed successfully!")

            return self.final_taxonomy

        except Exception as e:
            self.logger.error(f"Step-wise taxonomy generation failed: {str(e)}")
            raise


# Example usage
async def taxonomy_generation_v1_example():
    """Example of how to use the TaxonomyGeneratorv1 class."""

    generator = TaxonomyGeneratorv1(
        intents_file="extracted_intents.csv",
        min_number=20,
        max_number=30,
        industry="Fitness Industry",
        intent_column="intent",
        output_file="generated_taxonomy_v1.txt",
        min_intent_frequency=2,
        max_retries=3,
        logger=logging.getLogger("TaxonomyGeneratorv1")
    )

    final_taxonomy = await generator.run_complete_taxonomy_pipeline()

    return final_taxonomy
