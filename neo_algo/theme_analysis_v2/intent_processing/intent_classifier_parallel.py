import pandas as pd
from typing import List, Optional, Tuple, Dict, Any
import time, re, asyncio, uuid, json, asyncio, logging
from pathlib import Path
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
    after_log,
)

from neo_algo.theme_analysis_v2.intent_processing.config import WorkflowConfig  # for exponential backoff
import asyncio
import httpx
from neo_algo.utils.portkey_utils import get_portkey_api_key
from .portkey_config_constants import PortkeyConfigIDs
from .shared_http_client import SharedPortkeyClient
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
from multiprocessing import Process, Queue, Event
from queue import Empty


class IntentClassifier:
    """
    A class to classify intents into theme/subtheme/microtheme taxonomy using Portkey AI service.
    Processes extracted intents and maps them to a predefined taxonomy structure.
    """
    THEME_INTENT_CLASSIFIER_PROMPT_ID = "pp-classifier-88710b"
    SUBTHEME_INTENT_CLASSIFIER_PROMPT_ID = "pp-new-subthe-66aea0"
    PORTKEY_API_KEY = get_portkey_api_key()
    PORTKEY_BASE_URL = "https://api.portkey.ai/v1"
    
    # Use config_id for Azure OpenAI + OpenAI fallback routing
    # Config ID is retrieved from portkey_config_constants.py
    PORTKEY_CONFIG_ID = PortkeyConfigIDs.GPT_4_1_MINI_CONFIG_ID
    
    def __init__(self, 
                 intents_file,  # Can be either file path (str) or DataFrame (pd.DataFrame)
                 taxonomy_file: str,
                 industry: str = "Fitness Industry",
                 intent_column: str = "intent",
                 batch_size: int = 5,
                 subtheme_batch_size: int = 5,
                 max_concurrent: int = 500,
                 output_file: str = "classified_intents.csv",
                 summary_column: str = "summary",
                 trace_id = None,
                 output_directory: str = "intent_processing_outputs",
                 logger=None,
                 metadata: Optional[Dict[str, Any]] = {},
                 shared_client: Optional[SharedPortkeyClient] = None):
        """
        Initialize the IntentClassifier.
        
        Args:
            intents_file: Path to CSV file containing extracted intents OR DataFrame directly
            taxonomy_file: Path to JSON file containing taxonomy structure
            industry: Industry context for classification
            intent_column: Name of column containing intents to classify
            batch_size: Number of intents to process in each batch
            max_concurrent: Maximum concurrent classification requests
            output_file: Path to output file for classified results
            metadata: Additional metadata to pass to portkey calls
            shared_client: Optional shared HTTP client for connection pooling
        """
        self.intents_file = intents_file
        self.taxonomy_file = taxonomy_file
        self.industry = industry
        self.intent_column = intent_column
        self.summary_column = summary_column
        self.batch_size = batch_size
        self.subtheme_batch_size = subtheme_batch_size
        self.max_concurrent = max_concurrent
        self.output_directory = output_directory
        self.output_file = Path(output_directory) / "classified_intents.csv"
        
        self.config = WorkflowConfig.load_from_env()        
        # Data storage for classification pipeline
        self.intents_df = None
        self.taxonomy_dict = None
        self.themes_dict = None
        self.theme_subtheme_map = None
        self.unique_intents = None
        self.classification_results = None
        self.subtheme_classification_results = None
        self.classified_theme_intents_df = None
        self.classified_subtheme_intents_df = None
        self.final_merged_df = None
        self._trace_id = trace_id if trace_id is not None else self.generate_trace_id()
        self._classification_trace_id = self.generate_trace_id()
        self.logger = logger
        self.metadata = metadata or {}
        self.collective_batch_size = 3000

        # Multiprocessing queues and events
        self.theme_to_subtheme_queue = Queue(maxsize=3)
        self.results_queue = Queue()  # For collecting final results
        
        # Shared HTTP client management
        self.shared_client = shared_client
        self._owns_client = shared_client is None
        
        # Track LLM call statistics - separate for theme and subtheme
        self._theme_total_calls = 0
        self._theme_failed_calls = 0
        self._subtheme_total_calls = 0
        self._subtheme_failed_calls = 0
        
        if self._owns_client:
            self.shared_client = SharedPortkeyClient(
                api_key=self.PORTKEY_API_KEY,
                base_url=self.PORTKEY_BASE_URL,
                config=self.PORTKEY_CONFIG_ID,
                metadata=self.metadata,
                request_timeout=60000,
            )

    def __getstate__(self):
        """Handle pickling by excluding non-picklable objects."""
        state = self.__dict__.copy()
        # Remove non-picklable shared client
        state['shared_client'] = None
        return state
    
    def __setstate__(self, state):
        """Handle unpickling by recreating shared client."""
        self.__dict__.update(state)
        # Always recreate the shared client in the new process
        # Even if the parent process had a shared client, the child process needs its own
        # Since we're creating a new client instance here, this process owns it and must clean it up.
        self._owns_client = True
        self.shared_client = SharedPortkeyClient(
            api_key=self.PORTKEY_API_KEY,
            base_url=self.PORTKEY_BASE_URL,
            config=self.PORTKEY_CONFIG_ID,
            metadata=self.metadata,
            request_timeout=60000,
        )
    
    def load_intents_data(self, additional_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Load intents data from CSV file or use DataFrame directly.
        
        Args:
            additional_columns: Optional list of additional columns to load
            
        Returns:
            DataFrame containing intents data
        """
        # Check if intents_file is already a DataFrame
        if isinstance(self.intents_file, pd.DataFrame):
            self.logger.info(f"Using DataFrame directly with {len(self.intents_file)} records")
            self.intents_df = self.intents_file
        else:
            # Handle file path
            self.logger.info(f"Loading intents data from: {self.intents_file}")
            
            # Determine columns to load
            columns_to_load = [self.intent_column]
            if additional_columns:
                columns_to_load.extend(additional_columns)
            
            try:
                # Read CSV with robust handling of mixed data types and problematic values
                self.intents_df = pd.read_csv(
                    self.intents_file, 
                    usecols=columns_to_load,
                    dtype=str,  # Treat all columns as strings to prevent parsing issues
                    na_values=["", "NA", "N/A", "NULL", "null", "en", "En", "EN", "es", "Es", "ES"],  # Handle common null values
                    keep_default_na=False  # Don't use default NA values
                )
            except ValueError as e:
                # If specific columns don't exist, load all columns
                self.logger.warning(f"Warning: {e}. Loading all columns.")
                # Read CSV with robust handling of mixed data types and problematic values
                self.intents_df = pd.read_csv(
                    self.intents_file,
                    dtype=str,  # Treat all columns as strings to prevent parsing issues
                    na_values=["", "NA", "N/A", "NULL", "null", "en", "En", "EN", "es", "Es", "ES"],  # Handle common null values
                    keep_default_na=False  # Don't use default NA values
                )
        
        self.logger.info(f"Loaded {len(self.intents_df)} intent records")

        # Filter out ERROR intents — these are extraction failures that don't need classification
        if self.intent_column in self.intents_df.columns:
            error_mask = self.intents_df[self.intent_column].isin(["ERROR", "ERROR - Processing failed"])
            error_count = error_mask.sum()
            if error_count > 0:
                self.logger.info(f"Filtered out {error_count} ERROR intents before classification")
                self.intents_df = self.intents_df[~error_mask]

        # Filter non-industry-relevant intents (handles both boolean and string types from CSV)
        if "industry_relevant" in self.intents_df.columns:
            col = self.intents_df["industry_relevant"]
            if col.dtype == object:
                # String column from CSV: compare case-insensitively
                relevant_mask = col.astype(str).str.strip().str.lower() == "true"
            else:
                # Boolean column from DataFrame
                relevant_mask = col.astype(bool)
            filtered_count = len(self.intents_df) - relevant_mask.sum()
            if filtered_count > 0:
                self.logger.info(f"Filtered out {filtered_count} non-industry-relevant intents")
            self.intents_df = self.intents_df[relevant_mask]

        # Extract unique intents for classification
        # use pandas to drop duplicates
        self.logger.info(f"intents_df: {list(self.intents_df.columns)}")
        unique_intents_df = self.intents_df.drop_duplicates(subset=[self.intent_column, self.summary_column], keep="first")
        unique_intents_df = unique_intents_df.reset_index(drop=True)
        self.logger.info(f"unique_intents_df: {list(unique_intents_df.columns)}")
        self.unique_intents = list(zip(unique_intents_df.index, unique_intents_df[self.intent_column], unique_intents_df[self.summary_column]))
        self.logger.info(f"{self.unique_intents[:5]}")
        self.logger.info(f"Found {len(self.unique_intents)} unique intents to classify")
        return self.intents_df

    @staticmethod
    def extract_json_array(json_str):
        # Find the first '[' and the last ']'
        start = json_str.find('[')
        end = json_str.rfind(']')
        if start == -1 or end == -1:
            raise ValueError("No JSON array found in string")
        return json_str[start:end+1]

    def _parse_taxonomy(self):
        taxonomy = self.taxonomy_dict["themes"]
        if isinstance(taxonomy, str):
            taxonomy_clean = self.extract_json_array(taxonomy)
            taxonomy_clean = re.sub(r',(\s*[}\]])', r'\1', taxonomy_clean)  # Remove trailing commas if needed
            taxonomy = json.loads(taxonomy_clean)

        self.theme_subtheme_map = {}
        self.themes_dict = []
        self.theme_prompt_str = ""

        for theme in taxonomy:
            theme_name = {"name": theme["main theme"], "summary":theme["summary"]}
            self.theme_prompt_str += f"Theme : { theme['main theme'] } , Theme Summary : { theme['summary'] } \n"
            self.themes_dict.append(theme_name)
            self.theme_subtheme_map[theme["main theme"]] = theme["subthemes"]
        
        return self.theme_subtheme_map
    
    def load_taxonomy(self) -> Dict[str, Any]:
        """
        Load taxonomy structure from JSON file.
        
        Returns:
            Dictionary containing taxonomy structure
        """
        self.logger.info(f"Loading taxonomy from: {self.taxonomy_file}")
        
        try:
            with open(self.taxonomy_file, 'r', encoding='utf-8') as file:
                self.taxonomy_dict = json.load(file)
            
            self.logger.info(f"Successfully loaded taxonomy structure")
            self._parse_taxonomy() #parse taxonomy to take out theme and theme-subtheme mapping.
            return self.taxonomy_dict
        
        except FileNotFoundError:
            raise FileNotFoundError(f"Taxonomy file not found: {self.taxonomy_file}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in taxonomy file: {e}")
    
    @staticmethod
    def generate_trace_id() -> str:
        """Generate a unique trace identifier for classification tracking."""
        return str(uuid.uuid4())
    
    def create_intent_batches(self, intents_list: List[str]) -> List[List[str]]:
        """
        Create batches of intents for processing.
        
        Args:
            intents_list: List of intents to batch
            
        Returns:
            List of intent batches
        """
        return [intents_list[i:i + self.batch_size] for i in range(0, len(intents_list), self.batch_size)]

    def create_subtheme_intent_batches(self, intents_list: List[str]) -> List[List[str]]:
        """
        Create batches of intents for processing.
        
        Args:
            intents_list: List of intents to batch
            
        Returns:
            List of intent batches
        """
        return [intents_list[i:i + self.subtheme_batch_size] for i in range(0, len(intents_list), self.subtheme_batch_size)]
    
    def _format_metadata(self, metadata: dict):
        if metadata is None or len(metadata) == 0:
            return None
        pairs_formatted = ", ".join([f"\"{key}\": \"{value}\"" for key, value in metadata.items()])
        return "{" + pairs_formatted + "}"

    def prep_theme_classifier_data(self, intent_batch: List[str]) -> str:
            intent_index_map = {}
            intent_batch_str = ""
            valid_themes = {theme["name"] for theme in self.themes_dict}
            
            for intent_and_summary in intent_batch:
                original_index = intent_and_summary[0]
                intent = intent_and_summary[1]
                summary = intent_and_summary[2]
                intent_batch_str += f"intent_id: {original_index}, intent - {intent}, summary - {summary} | "
                intent_index_map[original_index] = {"intent": intent, "summary": summary}

            return intent_batch_str, intent_index_map
        
    async def request_portkey_completion(self, prompt_id: str, metadata: dict, variables: dict, request_timeout: float = 90.0) -> Dict[str, Any]:
        """Make API request using shared client pool."""
        return await self.shared_client.request_prompt_completion(
            prompt_id=prompt_id,
            variables=variables,
            metadata=metadata,
            timeout=request_timeout  # Use parameter instead of hardcoded value
        )

    def validate_theme_classifier_response(self, response: Dict[str, Any], intent_index_map: Dict[str, Any], len_intent_batch: int, trace_id: str) -> Dict[str, Any]:

        try:

            valid_themes = {theme["name"] for theme in self.themes_dict}
            result = json.loads(response)
            result = result.get("result", [])
            
            # Validate response format and content
            if not isinstance(result, list):
                raise ValueError("LLM response format invalid - result is not a list")
            
            classification_content = []
            invalid_response = False
            
            # Track the number of valid responses
            valid_response_count = 0
            
            for intent_id_theme in result:
                for intent_id_str, theme in intent_id_theme.items():
                    try:
                        # Validate intent ID
                        intent_id = int(intent_id_str)
                        if intent_id not in intent_index_map:
                            invalid_response = True
                            self.logger.error(f"Invalid intent ID {intent_id} in LLM response")
                            continue
                            
                        # Validate theme
                        if theme not in valid_themes and theme != "NA":
                            invalid_response = True
                            self.logger.error(f"Invalid theme {theme} in LLM response")
                            continue
                            
                        response = {
                            "theme": theme,
                            "intent": intent_index_map[intent_id]["intent"],
                            "summary": intent_index_map[intent_id]["summary"],
                            "index": intent_id
                        }
                        classification_content.append(response)
                        valid_response_count += 1
                        
                    except (ValueError, TypeError) as e:
                        invalid_response = True
                        self.logger.error(f"Error processing intent ID {intent_id_str}: {str(e)}")
                        continue
            
            # Check if number of responses matches number of inputs
            # Note: With Portkey caching enabled, retrying returns the same cached response
            # So we fill missing intents with NA instead of retrying
            if valid_response_count != len_intent_batch:
                self.logger.warning(
                    f"Response count mismatch (filling NA) - Trace ID: {trace_id}\n"
                    f"Expected {len_intent_batch} responses, got {valid_response_count} valid responses\n"
                )
                # Fill missing intents with NA (caching makes retry pointless)
                processed_intents = {item["index"] for item in classification_content}
                for index, intent_data in intent_index_map.items():
                    if index not in processed_intents:
                        classification_content.append({
                            "theme": "NA",
                            "intent": intent_data["intent"],
                            "summary": intent_data["summary"],
                            "index": index
                        })
                        self.logger.warning(f"Filled NA for missing intent ID {index}")

            # Only retry for format errors, not count mismatch (caching makes retry pointless for count issues)
            if invalid_response and valid_response_count == len_intent_batch:
                raise ValueError("Invalid response from LLM - retrying")

            # Ensure we have responses for all input intents (safety check)
            processed_intents = {item["intent"] for item in classification_content}
            for index, intent_data in intent_index_map.items():
                if intent_data["intent"] not in processed_intents:
                    # Add error response for missing intents
                    classification_content.append({
                        "theme": "NA",
                        "intent": intent_data["intent"],
                        "summary": intent_data["summary"],
                        "index": index
                    })
            
            classification_response = {
                "classification_trace": trace_id,
                "batch_response": classification_content
            }
            
            return classification_response
            
        except Exception as e:
            raise ValueError(f"Response validation failed: {str(e)}") from e

    async def extract_themes_with_retry(self, intent_batch: List[str] ) -> Dict[str, Any]:
        """
        Wrapper method that extracts intents with automatic retry logic.
        
        Args:
            review: The review text to extract intents from
            original_row_id: The original row ID for tracking
            
        Returns:
            Dict containing the validated intent response or error response if all retries fail
        """
        trace_id = self.generate_trace_id()

        intent_batch_str, intent_index_map = self.prep_theme_classifier_data(intent_batch)

        variables = {
            "industry": self.industry,
            "themes": str(self.themes_dict),
            "intents": intent_batch_str
        }

        metadata = {
            "_classification_trace_id": trace_id,
            "_classification_global_trace": self._classification_trace_id,
            "_dts_trace_id": self._trace_id,
            **self.metadata
        }

        len_intent_batch = len(intent_batch)

        # Track this theme classification LLM call
        self._theme_total_calls += 1

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=2, min=2, max=16),  # 2s, 4s, 8s
            before_sleep=before_sleep_log(self.logger, logging.WARNING),
            after=after_log(self.logger, logging.INFO)
        )
        async def _attempt_extraction():
            # Step 1: Make the API request
            api_response = await self.request_portkey_completion(prompt_id=self.THEME_INTENT_CLASSIFIER_PROMPT_ID, metadata=metadata, variables=variables)
            
            # Step 2: Check if request was successful
            if not api_response.get("success", False):
                error_msg = api_response.get("error", "Unknown API error")
                self.logger.warning(f"API request failed for trace {trace_id}: {error_msg}")
                raise Exception(f"API request failed: {error_msg}")
            
            # Step 3: Validate the response
            try:
                validated_response = self.validate_theme_classifier_response(
                    api_response["data"], 
                    intent_index_map, 
                    len_intent_batch, 
                    trace_id
                )
                return validated_response
            except ValueError as e:
                self.logger.warning(f"Response validation failed for trace id {trace_id}: {str(e)}")
                raise e
        
        try:
            # Attempt the extraction with retries
            return await _attempt_extraction()
            
        except Exception as final_error:
            # All retries failed - track this theme classification failure
            self._theme_failed_calls += 1
            self.logger.error(f"All retry attempts failed for trace id {trace_id}: {str(final_error)}")

            classification_content = []
            
            for index, intent_data in intent_index_map.items():
                classification_content.append({
                    "theme": "NA",
                    "intent": intent_data["intent"],
                    "summary": intent_data["summary"],
                    "index": index
                })

            error_response = {
                "classification_trace": trace_id,
                "batch_response": classification_content
            }
            
            return error_response

    @staticmethod
    def create_batches_from_entries(
        entries: List[Tuple[str, int]], 
        batch_size: int = 5000
    ) -> List[List[Tuple[str, int]]]:
        """
        Utility method to split a list of entries into batches of specified size.
        
        Args:
            entries: List of (review_text, original_row_id) tuples
            batch_size: Maximum number of entries per batch (default: 1000)
            
        Returns:
            List of batches, where each batch is a list of entry tuples
        """
        if not entries:
            return []
        
        batches = []
        for i in range(0, len(entries), batch_size):
            batch = entries[i:i + batch_size]
            batches.append(batch)
        
        return batches


    async def process_classification_batches(
        self,
        batches: List[List[str]],
        max_workers: int = 200,  # Reduced default for stability
        batch_timeout_seconds: float = 1500.0,  # 25 minutes per batch — logs show 9K+ item batches need 1164-1267s
        enable_adaptive_concurrency: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Process multiple batches of text entries for intent classification with high concurrency.
        Processes batches sequentially but entries within each batch concurrently.

        CRITICAL: Uses timeout-protected gather to prevent indefinite hangs.
        NEW: Includes adaptive concurrency and network health monitoring.

        Args:
            batches: List of batches, where each batch is a list of intent batches
            max_workers: Initial maximum concurrent workers (default: 200)
            batch_timeout_seconds: Timeout per batch in seconds (default: 600s = 10 min)
            enable_adaptive_concurrency: If True, automatically adjust concurrency based on success rate

        Returns:
            List of all classification results from all batches
        """
        from .async_retry_utils import (
            gather_with_timeout_and_retry,
            AdaptiveConcurrency,
            log_network_stats,
            check_and_alert_health,
        )

        if not batches:
            self.logger.warning("No batches provided for processing")
            return []

        all_results = []
        all_errors = []
        total_entries = sum(len(batch) for batch in batches)
        processed_entries = 0

        # Initialize adaptive concurrency controller
        concurrency = AdaptiveConcurrency(
            initial=max_workers,
            min_val=50,
            max_val=500,
        ) if enable_adaptive_concurrency else None

        self.logger.info(
            f"🚀 Starting classification batch processing: {len(batches)} batches, "
            f"{total_entries} total entries, initial_workers={max_workers}, "
            f"batch_timeout={batch_timeout_seconds}s, "
            f"adaptive_concurrency={'ON' if enable_adaptive_concurrency else 'OFF'}"
        )

        start_time = time.time()

        # Process each batch sequentially
        for batch_idx, batch in enumerate(batches):
            if not batch:
                self.logger.warning(f"Batch {batch_idx + 1} is empty, skipping")
                continue

            batch_start_time = time.time()

            # Get current concurrency level (adaptive or fixed)
            current_workers = concurrency.current if concurrency else max_workers

            self.logger.info(
                f"📦 Processing batch {batch_idx + 1}/{len(batches)} "
                f"({len(batch)} entries, concurrency={current_workers})"
            )

            async def process_single_entry(intent_batch: List[str]):
                """Process a single entry"""
                return await self.extract_themes_with_retry(intent_batch)

            try:
                # CRITICAL FIX: Use gather_with_timeout_and_retry for automatic retry of timed-out items
                batch_results, batch_errors, batch_stats = await gather_with_timeout_and_retry(
                    items=batch,
                    process_func=process_single_entry,
                    max_concurrent=current_workers,
                    timeout_seconds=batch_timeout_seconds,
                    batch_name=f"Classification Batch {batch_idx + 1}",
                    logger=self.logger,
                    # Reduced 3 → 1 — tenacity + Portkey already retry. See
                    # intent_extractor_less_io.py for the amplification rationale.
                    max_retry_rounds=1,
                    retry_timeout_multiplier=1.5,
                    retry_concurrency_divisor=1.0,
                    min_concurrency=20,
                    circuit_breaker_failure_rate=0.9,
                )

                # Filter out None results and add to all_results
                valid_results = [result for result in batch_results if result is not None]
                all_results.extend(valid_results)
                all_errors.extend(batch_errors)

                # Calculate batch metrics from stats
                success_count = batch_stats.get("total_success", len(valid_results))
                failure_count = batch_stats.get("total_failed", len(batch_errors))
                timeout_count = 0
                timed_out = batch_stats.get("rounds", 1) > 1

                self.logger.info("Sending to subtheme classifier")

                # Send to subtheme classifier process through multiprocessing queue
                # Only send if we have valid results
                if valid_results:
                    self.theme_to_subtheme_queue.put(valid_results)

                batch_duration = time.time() - batch_start_time
                processed_entries += len(batch)

                status_icon = "⚠️" if failure_count > 0 else "✅"
                self.logger.info(
                    f"{status_icon} Batch {batch_idx + 1} completed in {batch_duration:.2f}s "
                    f"({success_count}/{len(batch)} successful, {batch_stats.get('rounds', 1)} rounds) "
                    f"[{processed_entries}/{total_entries} total processed]"
                )

                # Update adaptive concurrency based on batch results
                if concurrency:
                    adjustment = concurrency.record_batch(
                        success_count=success_count,
                        failure_count=failure_count,
                        timeout_count=timeout_count,
                        logger=self.logger
                    )
                    if adjustment["adjusted"]:
                        self.logger.info(
                            f"🔧 Concurrency adjusted: {adjustment['old']} → {adjustment['new']} "
                            f"({adjustment['reason']})"
                        )

                # Check network health periodically (every 5 batches)
                if hasattr(self, 'shared_client') and self.shared_client and batch_idx % 5 == 0:
                    check_and_alert_health(
                        self.shared_client,
                        stage_name=f"Classification (batch {batch_idx + 1})",
                        logger=self.logger,
                        raise_on_critical=False  # Don't stop, just warn
                    )

                # Brief pause between batches to prevent overwhelming the system
                if batch_idx < len(batches) - 1:  # Don't sleep after last batch
                    await asyncio.sleep(0.1)

            except Exception as e:
                self.logger.error(
                    f"❌ Batch {batch_idx + 1} failed: {str(e)}"
                )
                # Continue processing other batches even if one fails
                continue

        total_duration = time.time() - start_time
        success_rate = (len(all_results) / total_entries * 100) if total_entries > 0 else 0

        self.logger.info(
            f"🎯 Classification batch processing completed in {total_duration:.2f}s"
        )
        self.logger.info(
            f"📊 Results: {len(all_results)}/{total_entries} entries processed "
            f"({success_rate:.1f}% success rate), Errors: {len(all_errors)}"
        )
        if total_duration > 0:
            self.logger.info(
                f"⚡ Throughput: {len(all_results) / total_duration:.1f} entries/second"
            )

        # Log adaptive concurrency stats if enabled
        if concurrency:
            stats = concurrency.get_stats()
            self.logger.info(
                f"🔧 Adaptive Concurrency Stats: "
                f"final={stats['current_concurrency']}, "
                f"adjustments={stats['adjustments_made']}, "
                f"overall_success={stats['overall_success_rate_pct']:.1f}%"
            )

        # Log network stats at end of stage
        if hasattr(self, 'shared_client') and self.shared_client:
            log_network_stats(
                self.shared_client,
                stage_name="Theme Classification",
                logger=self.logger
            )

        return all_results


    def prep_subtheme_classifier_data(self, theme_result_intents: List[str]) -> str:
        # Build intent batch string and index map
        intent_batch_str = ""
        intent_index_map = {}
        theme = theme_result_intents["theme"]

        # Get valid subthemes for this theme
        valid_subthemes = set()
        if theme in self.theme_subtheme_map:
            # Loop through subthemes and collect only the subtheme names
            for subtheme_obj in self.theme_subtheme_map[theme]:
                if "subtheme" in subtheme_obj:
                    valid_subthemes.add(subtheme_obj["subtheme"])
        
        for item in theme_result_intents["batch"]:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise ValueError(f"Invalid batch item format: {item}")
                
            index, intent, summary = item
            intent_batch_str += f"'index_id' : {index}, 'intent' : {intent}, 'summary' : {summary} | "
            intent_index_map[str(index)] = {"index": index, "intent": intent, "summary": summary}

        # Get subthemes string for the theme
        if theme not in self.theme_subtheme_map:
            subtheme_str = "NA"
        else:
            subtheme_str = str(self.theme_subtheme_map[theme])
        
        return subtheme_str, intent_batch_str, theme, intent_index_map, valid_subthemes


    def validate_subtheme_classifier_response(self, response: Dict[str, Any], theme_result_intents: Dict[str, Any], intent_index_map: Dict[str, Any], valid_subthemes: set, theme: str, trace_id: str) -> Dict[str, Any]:

        try:
            result = json.loads(response)
            result = result.get("results", [])
            
            # Validate response format
            if not isinstance(result, list):
                raise ValueError("LLM response format invalid - results is not a list")
            
            classification_content = []
            invalid_response = False
            valid_response_count = 0  # Track number of valid responses
            
            for intent_id_subtheme in result:
                for intent_id_str, subtheme_data in intent_id_subtheme.items():
                    try:
                        # Validate intent ID exists in our input map
                        if intent_id_str not in intent_index_map:
                            invalid_response = True
                            self.logger.error(f"Invalid intent ID {intent_id_str} in LLM response")
                            continue
                        
                        # Validate subtheme data format
                        if not isinstance(subtheme_data, list) or len(subtheme_data) != 2:
                            invalid_response = True
                            self.logger.error(f"Invalid subtheme data format for intent {intent_id_str}")
                            # Instead of continue, use default values
                            subtheme_data = ["NA", "NA"]
                        
                        subtheme, microtheme = subtheme_data
                        
                        # Validate only subtheme against taxonomy
                        if valid_subthemes and subtheme not in valid_subthemes and subtheme != "NA":
                            invalid_response = True
                            self.logger.error(f"Invalid subtheme {subtheme} for theme {theme}")
                            # Instead of continue, use "NA"
                            subtheme = "NA"
                            microtheme = "NA"
                        
                        response = {
                            "theme": theme,
                            "index": int(intent_index_map[intent_id_str]["index"]),
                            "subtheme": subtheme if len(subtheme) > 1 else "NA",
                            "microtheme": microtheme if len(microtheme) > 1 else "NA"
                        }
                        classification_content.append(response)
                        valid_response_count += 1
                        
                    except (ValueError, TypeError, KeyError) as e:
                        invalid_response = True
                        self.logger.error(f"Error processing intent ID {intent_id_str}: {str(e)}")
                        # Instead of continue, add a default response
                        response = {
                            "theme": theme,
                            "index": int(intent_index_map[intent_id_str]["index"]) if intent_id_str in intent_index_map else None,
                            "subtheme": "NA",
                            "microtheme": "NA"
                        }
                        classification_content.append(response)
                        continue
            
            # Check if number of responses matches number of inputs
            # Note: With Portkey caching enabled, retrying returns the same cached response
            # So we fill missing intents with NA instead of retrying
            if valid_response_count != len(theme_result_intents["batch"]):
                self.logger.warning(
                    f"Response count mismatch in subtheme classification (filling NA) - Trace ID: {trace_id}\n"
                    f"Expected {len(theme_result_intents['batch'])} responses, got {valid_response_count} valid responses\n"
                    f"Theme: {theme}\n"
                    f"Input intents: {[item[1] for item in theme_result_intents['batch']]}"
                )

            # Add default responses for any missing intents (caching makes retry pointless)
            for intent_id, intent_data in intent_index_map.items():
                if not any(r["index"] == intent_data["index"] for r in classification_content):
                    response = {
                        "theme": theme,
                        "index": int(intent_data["index"]),
                        "subtheme": "NA",
                        "microtheme": "NA"
                    }
                    classification_content.append(response)
                    self.logger.warning(f"Filled NA for missing intent ID {intent_id}")

            # Only retry for critical format errors where we got 0 valid responses
            # With caching enabled, retrying count mismatches returns the same response
            if invalid_response and valid_response_count == 0:
                raise ValueError("Invalid response from LLM - retrying")
            
            # Ensure we have responses for all input intents
            processed_indices = {item["index"] for item in classification_content}
            for index_str, intent_data in intent_index_map.items():
                if intent_data["index"] not in processed_indices:
                    # Add error response for missing intents
                    classification_content.append({
                        "theme": theme,
                        "index": int(intent_data["index"]),
                        "subtheme": "NA",
                        "microtheme": "NA"
                    })
            
            classification_response = {
                "classification_trace": trace_id,
                "batch_response": classification_content
            }
            return classification_response
            
        except Exception as e:
            raise ValueError(f"Response validation failed: {str(e)}") from e

    async def extract_subthemes_with_retry(self, theme_result_intents: List[str] ) -> Dict[str, Any]:
        """
        Wrapper method that extracts intents with automatic retry logic.
        
        Args:
            review: The review text to extract intents from
            original_row_id: The original row ID for tracking
            
        Returns:
            Dict containing the validated intent response or error response if all retries fail
        """

        trace_id = self.generate_trace_id()

        subtheme_str, intent_batch_str, theme, intent_index_map, valid_subthemes = self.prep_subtheme_classifier_data(theme_result_intents)

        variables = {
                    "industry": self.industry,
                    "subthemes": subtheme_str,
                    "theme": theme,
                    "intent": intent_batch_str
                }

        metadata = {
                "_classification_trace_id": trace_id,
                "_classification_global_trace": self._classification_trace_id,
                "_dts_trace_id": self._trace_id,
                **self.metadata
            }

        # Track this subtheme classification LLM call
        self._subtheme_total_calls += 1

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=2, min=2, max=16),  # 2s, 4s, 8s
            before_sleep=before_sleep_log(self.logger, logging.WARNING),
            after=after_log(self.logger, logging.INFO)
        )
        async def _attempt_extraction():
            # Step 1: Make the API request
            api_response = await self.request_portkey_completion(prompt_id=self.SUBTHEME_INTENT_CLASSIFIER_PROMPT_ID, metadata=metadata, variables=variables)
            
            # Step 2: Check if request was successful
            if not api_response.get("success", False):
                error_msg = api_response.get("error", "Unknown API error")
                self.logger.warning(f"API request failed for trace {trace_id}: {error_msg}")
                raise Exception(f"API request failed: {error_msg}")
            
            # Step 3: Validate the response
            try:
                validated_response = self.validate_subtheme_classifier_response(
                    api_response["data"],    
                    theme_result_intents,   
                    intent_index_map, 
                    valid_subthemes, 
                    theme, 
                    trace_id
                )
                return validated_response
            except ValueError as e:
                self.logger.warning(f"Response validation failed for trace id {trace_id}: {str(e)}")
                raise e
        
        try:
            # Attempt the extraction with retries
            return await _attempt_extraction()
            
        except Exception as final_error:
            # All retries failed - track this subtheme classification failure
            self._subtheme_failed_calls += 1
            self.logger.error(f"All retry attempts failed for trace id {trace_id}: {str(final_error)}")

            classification_content = []
            
            for index_str, intent_data in intent_index_map.items():
                classification_content.append({
                    "theme": theme,
                    "index": int(intent_data["index"]),
                    "subtheme": "NA",
                    "microtheme": "NA"
                })

            error_response = {
                "classification_trace": trace_id,
                "batch_response": classification_content
            }
            
            return error_response


    async def process_subtheme_classification_batches(
        self,
        batches: List[Dict[str, Any]],
        max_workers: int = 500,
        batch_timeout_seconds: float = 1500.0,  # 25 minutes per batch — logs show 9K+ item batches need 1164-1267s
    ) -> List[Dict[str, Any]]:
        """
        Process multiple batches of subtheme classification with high concurrency.
        Processes batches sequentially but entries within each batch concurrently.

        CRITICAL: Uses timeout-protected gather to prevent indefinite hangs.

        Args:
            batches: List of batches for subtheme classification
            max_workers: Maximum number of concurrent workers (default: 500)
            batch_timeout_seconds: Timeout per batch in seconds (default: 600s = 10 min)

        Returns:
            List of all subtheme classification results from all batches
        """
        from .async_retry_utils import gather_with_timeout_and_retry

        if not batches:
            self.logger.warning("No batches provided for processing")
            return []

        all_results = []
        all_errors = []
        total_entries = len(batches)
        processed_entries = 0

        self.logger.info(
            f"🚀 Starting subtheme batch processing: {len(batches)} batches, "
            f"{total_entries} total entries, {max_workers} max workers, "
            f"batch_timeout={batch_timeout_seconds}s"
        )

        start_time = time.time()

        # Process each batch sequentially
        for batch_idx, batch in enumerate(batches):
            if not batch:
                self.logger.warning(f"Batch {batch_idx + 1} is empty, skipping")
                continue

            batch_start_time = time.time()
            self.logger.info(
                f"📦 Processing subtheme batch {batch_idx + 1}/{len(batches)} "
            )

            async def process_single_entry(theme_batch: List[str]):
                """Process a single entry"""
                return await self.extract_subthemes_with_retry(theme_batch)

            try:
                # CRITICAL FIX: Use gather_with_timeout_and_retry for automatic retry of timed-out items
                batch_results, batch_errors, batch_stats = await gather_with_timeout_and_retry(
                    items=batch,
                    process_func=process_single_entry,
                    max_concurrent=max_workers,
                    timeout_seconds=batch_timeout_seconds,
                    batch_name=f"Subtheme Batch {batch_idx + 1}",
                    logger=self.logger,
                    # Reduced 3 → 1 — tenacity + Portkey already retry. See
                    # intent_extractor_less_io.py for the amplification rationale.
                    max_retry_rounds=1,
                    retry_timeout_multiplier=1.5,
                    retry_concurrency_divisor=1.0,
                    min_concurrency=20,
                    circuit_breaker_failure_rate=0.9,
                )

                # Filter out None results and add to all_results
                valid_results = [result for result in batch_results if result is not None]
                all_results.extend(valid_results)
                all_errors.extend(batch_errors)

                batch_duration = time.time() - batch_start_time
                processed_entries += len(batch)

                failure_count = batch_stats.get("total_failed", len(batch_errors))
                status_icon = "⚠️" if failure_count > 0 else "✅"
                self.logger.info(
                    f"{status_icon} Subtheme batch {batch_idx + 1} completed in {batch_duration:.2f}s "
                    f"({batch_stats.get('total_success', len(valid_results))}/{len(batch)} successful, "
                    f"{batch_stats.get('rounds', 1)} rounds) "
                    f"[{processed_entries}/{total_entries} total processed]"
                )

                # Brief pause between batches to prevent overwhelming the system
                if batch_idx < len(batches) - 1:  # Don't sleep after last batch
                    await asyncio.sleep(0.1)

            except Exception as e:
                self.logger.error(
                    f"❌ Subtheme classification batch {batch_idx + 1} failed: {str(e)}"
                )
                # Continue processing other batches even if one fails
                continue

        total_duration = time.time() - start_time
        success_rate = (len(all_results) / total_entries * 100) if total_entries > 0 else 0

        self.logger.info(
            f"🎯 Subtheme batch processing completed in {total_duration:.2f}s"
        )
        self.logger.info(
            f"📊 Results: {len(all_results)}/{total_entries} entries processed "
            f"({success_rate:.1f}% success rate), Errors: {len(all_errors)}"
        )
        self.logger.info(
            f"⚡ Throughput: {len(all_results) / total_duration:.1f} entries/second"
        )
        
        return all_results


    async def classify_theme_intents(self) -> List[Dict[str, Any]]:
        """
        Classify all unique intents using the taxonomy.
        
        Returns:
            List of classification results
        """
        if self.unique_intents is None:
            raise ValueError("Intents data not loaded. Call load_intents_data() first.")
        
        if self.taxonomy_dict is None:
            raise ValueError("Taxonomy not loaded. Call load_taxonomy() first.")
        
        self.logger.info(f"Classifying {len(self.unique_intents)} unique intents")
        self.logger.info(f"{self.unique_intents[:5]}")
        
        # Create intent batches
        intent_batches = self.create_intent_batches(self.unique_intents)
        
        batches = self.create_batches_from_entries(
                entries=intent_batches, 
                batch_size=self.collective_batch_size
            )
        
        self.logger.info(f"Classifying {len(self.unique_intents)} unique intents in {len(intent_batches)} batches")
        self.logger.info(f"Max concurrency: {self.max_concurrent}, Batch size: {self.batch_size}")

        classification_start_time = time.time()
        self.classification_results = await self.process_classification_batches(batches, max_workers=self.max_concurrent)
        total_classification_time = time.time() - classification_start_time
        
        self.logger.info(f"Completed intent classification in {total_classification_time:.2f} seconds")
        self.logger.info(f"Successfully classified {len(self.classification_results)} batches")

        self.parse_theme_classification_results()
        
        return self.classification_results

    def prepare_data_for_subtheme_classification(self, theme_classification_results: List[Dict[str, Any]]):

        if theme_classification_results is None:
            raise ValueError("Theme Classification results is empty")

        batched_dicts = []
        
        # Extract all batch responses from the list of results
        all_batch_responses = []
        for result in theme_classification_results:
            all_batch_responses.extend(result["batch_response"])
            
        classified_theme_intents_df = pd.DataFrame(all_batch_responses)

        print("The theme classification results columns are: ", classified_theme_intents_df.columns)
        
        for theme, group_df in classified_theme_intents_df.groupby("theme"):

            if theme == 'NA':
                continue
            # Step 1: Build list of tuples
            records = list(zip(group_df["index"], group_df["intent"], group_df["summary"]))            
            # Step 2: Split into batches
            batches = self.create_subtheme_intent_batches(records)
            
            # Step 3: Create one dictionary per batch
            for batch in batches:
                batched_dicts.append({
                    "theme": theme,
                    "batch": batch
                })
                
        return batched_dicts
        


    def parse_theme_classification_results(self) -> pd.DataFrame:
        """
        Parse classification results into a structured DataFrame.
        
        Returns:
            DataFrame with classified intents and taxonomy mappings
        """
        if self.classification_results is None:
            raise ValueError("No classification results to parse. Call classify_intents() first.")
        
        all_classified_data = []
        
        for result in self.classification_results:
            classification_trace = result["classification_trace"]
            
            try:
                # Parse the JSON response
                batch_classifications = result["batch_response"]
                
                for intent_and_theme in batch_classifications:
                    # Skip invalid entries
                    if str(intent_and_theme["intent"]).startswith("Intent"):
                        continue
                    
                    all_classified_data.append({
                        "intent": str(intent_and_theme["intent"]),
                        "theme": str(intent_and_theme["theme"]), #handle none in the theme_classifier step itself
                        "summary": str(intent_and_theme["summary"]),
                        "index": intent_and_theme["index"],
                        "classification_trace": classification_trace
                    })
                    
            except (json.JSONDecodeError, KeyError, IndexError) as parse_error:
                self.logger.error(f"Failed to parse classification result: {parse_error}")
                continue
        
        self.classified_theme_intents_df = pd.DataFrame(all_classified_data)
        self.logger.info(f"Classified theme intents dataframe height: {len(self.classified_theme_intents_df)}")
        
        self.logger.info(f"Parsed {len(self.classified_theme_intents_df)} classified intents")
        return self.classified_theme_intents_df

    def parse_subtheme_classification_results(self) -> pd.DataFrame:
        """
        Parse classification results into a structured DataFrame.
        
        Returns:
            DataFrame with classified intents and taxonomy mappings
        """
        if self.subtheme_classification_results is None:
            raise ValueError("No classification results to parse. Call classify_intents() first.")
        
        all_classified_data = []
        
        for result in self.subtheme_classification_results:
            classification_trace = result["classification_trace"]
            
            try:
                # Parse the JSON response
                batch_classifications = result["batch_response"]
                
                for intent_and_subthemetheme in batch_classifications:
                    
                    try:
                        index_val = int(intent_and_subthemetheme["index"])
                    except ValueError:
                        index_val = None  # or continue to skip this entry

                    all_classified_data.append({
                        "index": index_val,
                        #"theme": intent_and_subthemetheme["theme"],
                        "subtheme": intent_and_subthemetheme["subtheme"],
                        "microtheme": intent_and_subthemetheme["microtheme"],
                        "classification_trace_subtheme": classification_trace
                    })
                    
            except (json.JSONDecodeError, KeyError, IndexError) as parse_error:
                self.logger.error(f"Failed to parse classification result: {parse_error}")
                continue
        
        self.classified_subtheme_intents_df = pd.DataFrame(all_classified_data)

        
        self.logger.info(f"Parsed {len(self.classified_subtheme_intents_df)} classified intents")
        return self.classified_subtheme_intents_df
    
    def merge_with_original_data(self, additional_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Merge classified intents with original data.
        
        Args:
            additional_columns: Additional columns to include in the merge
            
        Returns:
            Merged DataFrame with original data and classifications
        """
        if self.intents_df is None:
            raise ValueError("Original intents data not available. Call load_intents_data() first.")
        
        if self.classified_theme_intents_df is None:
            raise ValueError("Classified intents not available. Call parse_classification_results() first.")
        
        
        # If additional columns were not loaded initially, reload the data
        if additional_columns:
            columns_to_load = [self.intent_column ] + additional_columns
            
            # Check if intents_file is a DataFrame or file path
        if isinstance(self.intents_file, pd.DataFrame):
            # Use the DataFrame directly
            full_intents_df = self.intents_file
            
            # Filter to only include the required columns if they exist
            available_columns = [col for col in columns_to_load if col in full_intents_df.columns]
            if available_columns:
                full_intents_df = full_intents_df[available_columns]
        else:
            # Handle file path
            try:
                # Read CSV with robust handling of mixed data types and problematic values
                full_intents_df = pd.read_csv(
                    self.intents_file, 
                    usecols=columns_to_load,
                    dtype=str,  # Treat all columns as strings to prevent parsing issues
                    na_values=["", "NA", "N/A", "NULL", "null", "en", "En", "EN", "es", "Es", "ES"],  # Handle common null values
                    keep_default_na=False  # Don't use default NA values
                )
            except ValueError:
                # Read CSV with robust handling of mixed data types and problematic values
                full_intents_df = pd.read_csv(
                    self.intents_file,
                    dtype=str,  # Treat all columns as strings to prevent parsing issues
                    na_values=["", "NA", "N/A", "NULL", "null", "en", "En", "EN", "es", "Es", "ES"],  # Handle common null values
                    keep_default_na=False  # Don't use default NA values
                )

        if self.classified_theme_intents_df.empty or 'index' not in self.classified_theme_intents_df.columns:
            from neo_algo.theme_analysis_v2.dts_pipeline_executor.exceptions import DTSV2LLMError
            raise DTSV2LLMError(
                message="Intent classification failed — theme classification returned 0 results. LLM service may be unavailable.",
                resolution_method="Retry the pipeline. Check Portkey/Azure OpenAI status before retrying."
            )
        self.classified_theme_intents_df['index'] = self.classified_theme_intents_df['index'].astype(int)

        if self.classified_subtheme_intents_df.empty or 'index' not in self.classified_subtheme_intents_df.columns:
            from neo_algo.theme_analysis_v2.dts_pipeline_executor.exceptions import DTSV2LLMError
            raise DTSV2LLMError(
                message="Intent classification failed — subtheme classification returned 0 results. LLM service may be unavailable.",
                resolution_method="Retry the pipeline. Check Portkey/Azure OpenAI status before retrying."
            )
        self.classified_subtheme_intents_df['index'] = self.classified_subtheme_intents_df['index'].astype(int)
        
        # Join theme and subtheme
        self.classified_theme_intents_df = self.classified_theme_intents_df.merge(
            self.classified_subtheme_intents_df,
            on=["index"],
            how="left"
        )
        
        # Merge with classifications
        self.final_merged_df = full_intents_df.merge(
            self.classified_theme_intents_df,
            on=[self.intent_column, self.summary_column],
            how="left"
        )
        
        # Add seed flag
        self.final_merged_df["seed"] = "FALSE"
        
        self.logger.info(f"Merged data contains {len(self.final_merged_df)} records")
        return self.final_merged_df 
       
    def save_results(self, output_file: Optional[str] = None) -> None:
        """
        Save classified results to CSV file.
        
        Args:
            output_file: Optional override for output file path
        """
        if self.final_merged_df is None:
            raise ValueError("No merged data to save. Call merge_with_original_data() first.")
        
        save_path = output_file or self.output_file
        self.final_merged_df.to_csv(save_path, index=False)
        self.logger.info(f"Classification results saved to: {save_path}")
    
    def get_classification_summary(self) -> pd.DataFrame:
        """
        Get a summary of classification results by theme/subtheme.
        
        Returns:
            DataFrame with classification distribution
        """
        if self.final_merged_df is None:
            raise ValueError("No classified data available.")
        self.logger.info(f"Final merged dataframe columns: {list(self.final_merged_df.columns)}")
        
        # Fill null values
        self.final_merged_df["theme"] = self.final_merged_df["theme"].fillna("NA")
        self.final_merged_df["subtheme"] = self.final_merged_df["subtheme"].fillna("NA")
        self.final_merged_df["microtheme"] = self.final_merged_df["microtheme"].fillna("NA")
        
        summary = (
            self.final_merged_df
            .groupby(["theme", "subtheme"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )        
        self.logger.info(f"Summary: {summary}")
        return summary

    
    
    def subtheme_classifier_process(self):
        """Process function for subtheme classification.

        CRITICAL: Uses timeout on queue.get() to prevent indefinite hangs when
        theme classifier is stuck or has crashed.
        """
        # Queue timeout in seconds - prevents indefinite blocking
        QUEUE_TIMEOUT_SECONDS = 300  # 5 minutes

        async def run_subtheme_classifier():
            all_results = []
            consecutive_timeouts = 0
            max_consecutive_timeouts = 3  # Give up after 3 consecutive timeouts

            while True:
                try:
                    # CRITICAL FIX: Use timeout to prevent indefinite blocking
                    # If theme classifier hangs, this will timeout and we can decide
                    # whether to continue waiting or give up
                    try:
                        theme_results = self.theme_to_subtheme_queue.get(
                            timeout=QUEUE_TIMEOUT_SECONDS
                        )
                        consecutive_timeouts = 0  # Reset on successful get
                    except Empty:
                        consecutive_timeouts += 1
                        self.logger.warning(
                            f"⏱️ Queue timeout waiting for theme results "
                            f"({consecutive_timeouts}/{max_consecutive_timeouts}). "
                            f"Theme classifier may be slow or stuck."
                        )

                        if consecutive_timeouts >= max_consecutive_timeouts:
                            self.logger.error(
                                f"🚨 {max_consecutive_timeouts} consecutive queue timeouts. "
                                f"Assuming theme classifier has failed. Returning partial results."
                            )
                            break
                        continue

                    if theme_results is None:  # Check for sentinel value
                        self.logger.info("Received completion signal from theme classifier")
                        break

                    # Process the batch
                    theme_batches = self.prepare_data_for_subtheme_classification(theme_results)
                    batches = self.create_batches_from_entries(
                        entries=theme_batches,
                        batch_size=self.collective_batch_size
                    )

                    results = await self.process_subtheme_classification_batches(batches, max_workers=self.max_concurrent)
                    all_results.extend(results)

                except Exception as e:
                    self.logger.error(f"Error in subtheme classifier: {str(e)}")
                    continue

            # Send results and stats back through results queue
            self.results_queue.put(all_results)
            # Also send subtheme stats
            self.results_queue.put({
                "subtheme_stats": {
                    "subtheme_total_calls": self._subtheme_total_calls,
                    "subtheme_failed_calls": self._subtheme_failed_calls,
                }
            })
            self.results_queue.put(None)  # Signal completion

        # Create a new event loop for this subprocess
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(run_subtheme_classifier())
        finally:
            loop.close()

    async def run_parallel_classification(self):
        """
        Run theme and subtheme classification in parallel using multiprocessing.

        CRITICAL: Uses timeout on queue operations to prevent indefinite hangs.
        """
        # Timeout for waiting on results queue
        RESULTS_QUEUE_TIMEOUT = 600  # 10 minutes
        MAX_RESULT_TIMEOUTS = 3

        # Start the subtheme classifier in a separate process
        subtheme_process = Process(target=self.subtheme_classifier_process)
        subtheme_process.start()

        # Run theme classification in main process
        await self.classify_theme_intents()

        # Signal completion to subtheme classifier
        self.theme_to_subtheme_queue.put(None)

        # Collect results from the subtheme classifier with timeout protection
        self.subtheme_classification_results = []
        consecutive_timeouts = 0

        while True:
            try:
                # CRITICAL FIX: Use timeout to prevent indefinite blocking
                result = self.results_queue.get(timeout=RESULTS_QUEUE_TIMEOUT)
                consecutive_timeouts = 0  # Reset on successful get

                if result is None:
                    break
                if isinstance(result, list):
                    self.subtheme_classification_results.extend(result)
                elif isinstance(result, dict) and "subtheme_stats" in result:
                    # Merge subtheme stats from subprocess
                    stats = result["subtheme_stats"]
                    self._subtheme_total_calls += stats.get("subtheme_total_calls", 0)
                    self._subtheme_failed_calls += stats.get("subtheme_failed_calls", 0)

            except Empty:
                consecutive_timeouts += 1
                self.logger.warning(
                    f"⏱️ Results queue timeout ({consecutive_timeouts}/{MAX_RESULT_TIMEOUTS}). "
                    f"Subtheme classifier may be slow or stuck."
                )

                if consecutive_timeouts >= MAX_RESULT_TIMEOUTS:
                    self.logger.error(
                        f"🚨 {MAX_RESULT_TIMEOUTS} consecutive results queue timeouts. "
                        f"Proceeding with partial results."
                    )
                    break

        # Wait for subtheme process to complete with timeout
        subtheme_process.join(timeout=60)  # 1 minute timeout for process join

        if subtheme_process.is_alive():
            self.logger.warning("⚠️ Subtheme process did not terminate, forcing termination")
            subtheme_process.terminate()
            subtheme_process.join(timeout=10)

        self.logger.info("Parallel classification completed successfully!")

    async def run_complete_classification_pipeline(self, 
                                                   include_all_columns: bool = True, 
                                                  additional_columns: Optional[List[str]] = None,
                                                  output_file: Optional[str] = None) -> pd.DataFrame:
        """
        Run the complete intent classification pipeline.
        
        Args:
            include_all_columns: bool to show if we want to include all input columns in output
            additional_columns: Optional additional columns to include in output
            output_file: Optional override for output file path
            
        Returns:
            Final DataFrame with classified intents
        """
        self.logger.info("Starting intent classification pipeline...")
        
        # Step 1: Load intents data
        self.load_intents_data(additional_columns)
        
        # Step 2: Load taxonomy
        self.load_taxonomy()
        
        # Step 3: Run parallel classification (theme and subtheme)
        await self.run_parallel_classification()

        self.parse_subtheme_classification_results()
        
        # Step 4: Merge with original data
        self.merge_with_original_data(additional_columns)
        
        # Step 5: Save results
        self.save_results(output_file)
        
        self.logger.info("Intent classification pipeline completed successfully!")
        
        # Cleanup shared client if we own it
        await self.cleanup()
        
        return self.final_merged_df
    
    def get_llm_call_stats(self) -> Dict[str, Any]:
        """
        Get statistics about LLM calls including failures after retries.
        
        Returns:
            Dict containing separate stats for theme and subtheme classification:
                - theme_total_calls, theme_failed_calls, theme_failure_rate
                - subtheme_total_calls, subtheme_failed_calls, subtheme_failure_rate
        """
        theme_failure_rate = (
            (self._theme_failed_calls / self._theme_total_calls * 100)
            if self._theme_total_calls > 0
            else 0.0
        )
        subtheme_failure_rate = (
            (self._subtheme_failed_calls / self._subtheme_total_calls * 100)
            if self._subtheme_total_calls > 0
            else 0.0
        )
        
        return {
            "theme_total_calls": self._theme_total_calls,
            "theme_failed_calls": self._theme_failed_calls,
            "theme_failure_rate": round(theme_failure_rate, 2),
            "subtheme_total_calls": self._subtheme_total_calls,
            "subtheme_failed_calls": self._subtheme_failed_calls,
            "subtheme_failure_rate": round(subtheme_failure_rate, 2),
        }

    async def cleanup(self):
        """Cleanup resources including shared HTTP client."""
        if self._owns_client and self.shared_client:
            try:
                await self.shared_client.aclose()
                stats = self.shared_client.get_stats()
                self.logger.info(
                    f"📊 HTTP Client Pool Stats: "
                    f"Total clients created: {stats['total_clients_created']}, "
                    f"Last client requests: {stats['current_client_requests']}"
                )
            except Exception as e:
                self.logger.warning(f"⚠️ Error closing shared client: {e}")

# Example usage
async def classification_example():
    """Example of how to use the IntentClassifier class."""
    
    classifier = IntentClassifier(
        intents_file='/Users/abhi/projects/auto hlg/Outputs/classifier test parallel/remaining_extracted_intents.csv',
        taxonomy_file='/Users/abhi/projects/auto hlg/Outputs/classifier test parallel/generated_taxonomy.txt',
        industry="Office Chairs",
        intent_column="intent",
        batch_size=5,
        max_concurrent=500,
        output_file='/Users/abhi/projects/auto hlg/Outputs/classifier test parallel/first_classifier_output.csv',
        logger=logging.getLogger("IntentClassifier")
    )
    
    print("Starting classification pipeline...")
    t1 = time.time()
    
    # Run the complete classification pipeline
    final_df = await classifier.run_complete_classification_pipeline(
        additional_columns=["Review", "excerpt", "sentiment", "summary"],
        output_file='/Users/abhi/projects/auto hlg/Outputs/classifier test parallel/first_classifier_output.csv'
    )

    t2 = time.time()
    print(f"Time taken to complete classification pipeline: {t2 - t1:.2f} seconds")
    classification_summary = classifier.get_classification_summary()
            

    
    print(f"Classification results shape: {final_df.shape}")
    print("\nClassification summary:" , classification_summary)

if __name__ == "__main__":
    # Run the classification example
    asyncio.run(classification_example()) 