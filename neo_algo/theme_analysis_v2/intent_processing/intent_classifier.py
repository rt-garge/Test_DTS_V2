import pandas as pd
from typing import List, Optional, Tuple, Dict, Any
import time, re, asyncio, uuid, json, asyncio, logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm.asyncio import tqdm_asyncio
from portkey_ai import Portkey
from .portkey_config_constants import PortkeyConfigIDs
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception,
)

from neo_algo.theme_analysis_v2.intent_processing.config import WorkflowConfig  # for exponential backoff
from neo_algo.utils.portkey_utils import get_portkey_api_key

from .batch_progress_tracker import BatchProgressTracker
from .intermediate_output_manager import IntermediateOutputManager
from .async_retry_utils import async_retry_with_timeout, safe_cancel_tasks, safe_gather_with_cleanup


class IntentClassifier:
    """
    A class to classify intents into theme/subtheme/microtheme taxonomy using Portkey AI service.
    Processes extracted intents and maps them to a predefined taxonomy structure.
    """
    THEME_INTENT_CLASSIFIER_PROMPT_ID = "pp-classifier-88710b"
    SUBTHEME_INTENT_CLASSIFIER_PROMPT_ID = "pp-new-subthe-66aea0"
    PORTKEY_API_KEY = get_portkey_api_key()  # Secure: Get from environment variable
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
                 metadata: Optional[Dict[str, Any]] = {}):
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
        
        # Initialize Portkey client with config_id for Azure OpenAI + OpenAI fallback
        # The config_id handles routing to Azure OpenAI with automatic fallback to OpenAI
        self.portkey_client = Portkey(
            base_url=self.PORTKEY_BASE_URL,
            api_key=self.PORTKEY_API_KEY,
            config=self.PORTKEY_CONFIG_ID
        )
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

        if "industry_relevant" in self.intents_df.columns:
            self.intents_df = self.intents_df[self.intents_df["industry_relevant"] == True]
        
        # Extract unique intents for classification
        # use pandas to drop duplicates
        self.logger.info(f"intents_df: {list(self.intents_df.columns)}")
        unique_intents_df = self.intents_df.drop_duplicates(subset=[self.intent_column, self.summary_column], keep="first")
        self.logger.info(f"unique_intents_df: {list(unique_intents_df.columns)}")
        self.unique_intents = list(zip(unique_intents_df[self.intent_column], unique_intents_df[self.summary_column]))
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
    
    @retry(
        wait=wait_random_exponential(multiplier=1, min=4, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception(Exception),
        before_sleep=lambda retry_state: print(f"Classification retry attempt {retry_state.attempt_number} after error. Waiting before next attempt...")
    )
    def classify_intent_batch_sync(self, intent_batch: List[str]) -> Dict[str, Any]:
        """
        Classify a batch of intents using Portkey AI (synchronous).
        
        Args:
            intent_batch: List of intents to classify
            
        Returns:
            Dictionary containing classification results with trace ID
        """
        trace_id = self.generate_trace_id()
        try:
            # Build intent map and batch string
            intent_index_map = {}
            intent_batch_str = ""
            valid_themes = {theme["name"] for theme in self.themes_dict}
            
            for index, intent_and_summary in enumerate(intent_batch):
                intent_batch_str += f"intent_id: {index}, intent - {intent_and_summary[0]}, summary - {intent_and_summary[1]} | "
                intent_index_map[index] = {"intent": intent_and_summary[0], "summary": intent_and_summary[1]}
            
            # Combine trace metadata with workflow metadata
            combined_metadata = {
                "_classification_trace_id": trace_id,
                "_classification_global_trace": self._classification_trace_id, 
                "_dts_trace_id": self._trace_id,
                **self.metadata
            }
            
            classification_completion = self.portkey_client.with_options(
                metadata=combined_metadata
            ).prompts.completions.create(
                prompt_id=self.THEME_INTENT_CLASSIFIER_PROMPT_ID,
                variables={
                    "industry": self.industry,
                    "themes": str(self.themes_dict),
                    "intents": intent_batch_str
                }
            )
            
            classification_content = classification_completion["choices"][0].message.content
            result = json.loads(classification_content)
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
                            "summary": intent_index_map[intent_id]["summary"]
                        }
                        classification_content.append(response)
                        valid_response_count += 1
                        
                    except (ValueError, TypeError) as e:
                        invalid_response = True
                        self.logger.error(f"Error processing intent ID {intent_id_str}: {str(e)}")
                        continue
            
            # Check if number of responses matches number of inputs
            if valid_response_count != len(intent_batch):
                invalid_response = True
                self.logger.error(
                    f"Response count mismatch - Trace ID: {trace_id}\n"
                    f"Expected {len(intent_batch)} responses, got {valid_response_count} valid responses\n"
                    f"Input intents: {[intent[0] for intent in intent_batch]}"
                )
            
            # If any validation failed, retry
            if invalid_response:
                raise ValueError("Invalid response from LLM - retrying")
                
            # Ensure we have responses for all input intents
            processed_intents = {item["intent"] for item in classification_content}
            for index, intent_data in intent_index_map.items():
                if intent_data["intent"] not in processed_intents:
                    # Add error response for missing intents
                    classification_content.append({
                        "theme": "NA",
                        "intent": intent_data["intent"],
                        "summary": intent_data["summary"]
                    })
            
            classification_response = {
                "classification_trace": trace_id,
                "batch_response": classification_content
            }
            
            return classification_response
            
        except Exception as e:
            # After all retries failed, return error responses for all intents
            self.logger.error(f"Final error in classification: {str(e)}")
            classification_content = []
            
            for index, intent_data in intent_index_map.items():
                classification_content.append({
                    "theme": "NA",
                    "intent": intent_data["intent"],
                    "summary": intent_data["summary"]
                })
            
            return {
                "classification_trace": trace_id,
                "batch_response": classification_content
            }
    
    async def classify_intent_batch_async(self, intent_batch: List[Dict[str, Any]], thread_executor: ThreadPoolExecutor) -> List[Dict[str, Any]]:
        """
        Async wrapper for intent batch classification.
        
        Args:
            intent_batch: List of intents to classify
            thread_executor: Thread pool executor
            
        Returns:
            Classification response dictionary
        """
        event_loop = asyncio.get_event_loop()
        return await event_loop.run_in_executor(
            thread_executor, self.classify_intent_batch_sync , intent_batch
        )

    @retry(
        wait=wait_random_exponential(multiplier=1, min=4, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception(Exception),
        before_sleep=lambda retry_state: print(f"Classification retry attempt {retry_state.attempt_number} after error. Waiting before next attempt...")
    )
    def classify_subtheme_intent_batch_sync(self, theme_result_intents: Dict[str, Any]) -> Dict[str, Any]:
        """
        Classify a batch of intents using Portkey AI (synchronous).
        
        Args:
            theme_result_intents: Dictionary containing theme and batch of intents to classify
            
        Returns:
            Dictionary containing classification results with trace ID
        """
        
        trace_id = self.generate_trace_id()

        try:
            # Validate input structure
            if not isinstance(theme_result_intents, dict):
                raise ValueError(f"Expected dict input, got {type(theme_result_intents)}")
            
            if "theme" not in theme_result_intents or "batch" not in theme_result_intents:
                raise ValueError("Input dict missing required keys 'theme' or 'batch'")
                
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
            
            # Combine trace metadata with workflow metadata
            combined_metadata = {
                "_classification_trace_id": trace_id,
                "_classification_global_trace": self._classification_trace_id, 
                "_dts_trace_id": self._trace_id,
                **self.metadata
            }
            
            classification_completion = self.portkey_client.with_options(
                metadata=combined_metadata
            ).prompts.completions.create(
                prompt_id=self.SUBTHEME_INTENT_CLASSIFIER_PROMPT_ID,
                variables={
                    "industry": self.industry,
                    "subthemes": subtheme_str,
                    "theme": theme,
                    "intent": intent_batch_str
                }
            )
            
            classification_content = classification_completion["choices"][0].message.content
            result = json.loads(classification_content)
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
                            "index": intent_index_map[intent_id_str]["index"],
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
                            "index": intent_index_map[intent_id_str]["index"] if intent_id_str in intent_index_map else None,
                            "subtheme": "NA",
                            "microtheme": "NA"
                        }
                        classification_content.append(response)
                        continue
            
            # Check if number of responses matches number of inputs
            if valid_response_count != len(theme_result_intents["batch"]):
                invalid_response = True
                self.logger.error(
                    f"Response count mismatch in subtheme classification - Trace ID: {trace_id}\n"
                    f"Expected {len(theme_result_intents['batch'])} responses, got {valid_response_count} valid responses\n"
                    f"Theme: {theme}\n"
                    f"Input intents: {[item[1] for item in theme_result_intents['batch']]}"
                )
        
            # Add default responses for any missing intents
            for intent_id, intent_data in intent_index_map.items():
                if not any(r["index"] == intent_data["index"] for r in classification_content):
                    response = {
                        "theme": theme,
                        "index": intent_data["index"],
                        "subtheme": "NA",
                        "microtheme": "NA"
                    }
                    classification_content.append(response)
                    invalid_response = True
                    self.logger.error(f"Adding default response for missing intent ID {intent_id}")
        
            # If any validation failed, retry
            if invalid_response:
                raise ValueError("Invalid response from LLM - retrying")
            
            # Ensure we have responses for all input intents
            processed_indices = {item["index"] for item in classification_content}
            for index_str, intent_data in intent_index_map.items():
                if intent_data["index"] not in processed_indices:
                    # Add error response for missing intents
                    classification_content.append({
                        "theme": theme,
                        "index": intent_data["index"],
                        "subtheme": "NA",
                        "microtheme": "NA"
                    })
            
            classification_response = {
                "classification_trace": trace_id,
                "batch_response": classification_content
            }
            
            return classification_response
            
        except Exception as e:
            # After all retries failed, return error responses for all intents
            self.logger.error(f"Final error in subtheme classification: {str(e)}")
            classification_content = []
            
            for index_str, intent_data in intent_index_map.items():
                classification_content.append({
                    "theme": theme,
                    "index": intent_data["index"],
                    "subtheme": "NA",
                    "microtheme": "NA"
                })
            
            return {
                "classification_trace": trace_id,
                "batch_response": classification_content
            }

    async def classify_subtheme_intent_batch_async(self, theme_result_intents: Dict[str, Any], thread_executor: ThreadPoolExecutor) -> Dict[str, Any]:
        """
        Async wrapper for intent batch classification.
        
        Args:
            intent_batch: List of intents to classify
            thread_executor: Thread pool executor
            
        Returns:
            Classification response dictionary
        """
        event_loop = asyncio.get_event_loop()
        return await event_loop.run_in_executor(
            thread_executor, self.classify_subtheme_intent_batch_sync , theme_result_intents
        )
    
    async def process_classification_batches(self, intent_batches: List[List[str]]) -> List[Dict[str, Any]]:
        """
        Process multiple intent batches asynchronously.

        Args:
            intent_batches: List of intent batches to process

        Returns:
            List of classification results
        """
        # Initialize progress tracker and output manager
        progress_tracker = BatchProgressTracker(
            total_batches=len(intent_batches),
            description="Classifying intents",
            update_interval=max(1, len(intent_batches) // 20)  # Update every 5%
        )

        output_manager = IntermediateOutputManager(
            output_dir=f"{self.output_directory}",
            stage_name="intent_classification",
            save_output=self.config.save_output  # Default to not saving output files
        )

        # Check for existing completed batches
        completed_batches = output_manager.get_completed_batches()
        self.logger.info(f"Completed batches: {completed_batches}")
        remaining_batches = []
        classification_results = []

        # Load existing results and identify remaining work
        for i, batch in enumerate(intent_batches):
            batch_id = f"{i:04d}"
            self.logger.info(f"Batch ID: {batch_id} , {batch_id in completed_batches}")
            if batch_id in completed_batches:
                existing_result = output_manager.load_batch_output(batch_id)
                if existing_result and existing_result.get("data"):
                    classification_results.extend(existing_result["data"])
                    progress_tracker.update(batch_id, {"status": "loaded_from_cache"})
                else:
                    self.logger.warning(f"Batch {batch_id} exists but has no valid data. Result: {existing_result}")
                    remaining_batches.append((i, batch))
            else:
                self.logger.info(f"Batch {batch_id} not found in completed batches")
                remaining_batches.append((i, batch))

        self.logger.info(f"📋 Found {len(completed_batches)} completed batches, {len(remaining_batches)} remaining")

        if not remaining_batches:
            self.logger.info("✅ All batches already completed!")
            return classification_results

        # Classification logic with concurrency control
        with ThreadPoolExecutor(max_workers=self.max_concurrent) as thread_executor:

            async def classify_single_batch_with_output(batch_info: Tuple[int, List[str]]) -> List[Dict[str, Any]]:
                batch_index, intent_batch = batch_info
                batch_id = f"{batch_index:04d}"
                try:
                    classification_result = await self.classify_intent_batch_async(intent_batch, thread_executor)
                    result_data = classification_result if isinstance(classification_result, list) else [classification_result]

                    output_manager.save_batch_output(
                        batch_id,  # Remove any 'batch_' prefix
                        result_data,
                        metadata={
                            "batch_size": len(intent_batch),
                            "processing_time": time.time(),
                            "success": True
                        }
                    )

                    progress_tracker.update(
                        batch_id,
                        {
                            "batch_size": len(intent_batch),
                            "results_count": len(result_data)
                        }
                    )

                    return result_data

                except Exception as classification_error:
                    logging.error(f"Classification failed for batch {batch_id}: {classification_error}")

                    output_manager.save_batch_output(
                        batch_id,
                        [],
                        metadata={
                            "error": str(classification_error),
                            "batch_size": len(intent_batch),
                            "success": False
                        }
                    )

                    progress_tracker.update(batch_id, {"status": "failed"})
                    return []

            async def limited_batch_gather() -> List[Dict[str, Any]]:
                results = []
                for i in range(0, len(remaining_batches), self.max_concurrent):
                    chunk = remaining_batches[i:i + self.max_concurrent]
                    
                    async def process_chunk():
                        tasks = [asyncio.create_task(classify_single_batch_with_output(b)) for b in chunk]
                        return await asyncio.gather(*tasks, return_exceptions=True)
                    
                    completed = await async_retry_with_timeout(
                        async_func=process_chunk,
                        max_retries=3,
                        timeout_seconds=1800,  # 15 minutes per attempt
                        operation_name=f"classification batch ({len(chunk)} tasks)",
                        logger=self.logger
                    )

                    for result in completed:
                        if isinstance(result, Exception):
                            logging.error(f"Batch task failed with exception: {result}")
                        else:
                            results.extend(result)
                return results

            # Run throttled gather
            classification_results.extend(await limited_batch_gather())

            # Optional: Force garbage collection to clean up file handles
            import gc
            gc.collect()

        return classification_results
    
    async def process_subtheme_classification_batches(self, intent_batches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process multiple intent batches asynchronously with progress tracking and intermediate storage.
        
        Args:
            intent_batches: List of intent batches to process
            
        Returns:
            List of classification results
        """
        classification_results = []
        
        # Initialize progress tracker and output manager
        progress_tracker = BatchProgressTracker(
            total_batches=len(intent_batches),
            description="Classifying Subthemes and Microthemes",
            update_interval=max(1, len(intent_batches) // 20)  # Update every 5%
        )
        
        output_manager = IntermediateOutputManager(
            output_dir=f"{self.output_directory}",
            stage_name="subtheme_classification",
            save_output=self.config.save_output  # Default to not saving output files
        )
        # Check for existing completed batches
        completed_batches = output_manager.get_completed_batches()
        remaining_batches = []
        
        # Load existing results and determine remaining work
        for idx, intent_batch in enumerate(intent_batches):
            batch_id = f"{idx:04d}"
            if batch_id in completed_batches:
                existing_result = output_manager.load_batch_output(f"{batch_id}")
                if existing_result and existing_result.get("data"):
                    classification_results.extend(existing_result["data"])
                    progress_tracker.update(batch_id, {"status": "loaded_from_cache"})
                else:
                    remaining_batches.append((batch_id, intent_batch))
            else:
                remaining_batches.append((batch_id, intent_batch))

        self.logger.info(f"📋 Found {len(classification_results)} existing results, {len(remaining_batches)} batches remaining")

        if not remaining_batches:
            self.logger.info("✅ All batches already completed!")
            return classification_results


        # Use context manager for proper resource cleanup
        with ThreadPoolExecutor(max_workers=self.max_concurrent) as thread_executor:
            concurrency_semaphore = asyncio.Semaphore(self.max_concurrent)

            async def classify_single_batch_with_output(batch_info: Tuple[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
                batch_id, intent_batch = batch_info
                
                async with concurrency_semaphore:
                    try:
                        classification_result = await self.classify_subtheme_intent_batch_async(intent_batch, thread_executor)
                        result_data = classification_result if isinstance(classification_result, list) else [classification_result]
                        
                        # Save batch results using correct method
                        output_manager.save_batch_output(
                            batch_id,
                            result_data,
                            metadata={
                                "batch_size": len(intent_batch) if isinstance(intent_batch, list) else 1,
                                "results_count": len(result_data),
                                "processing_time": time.time(),
                                "success": True
                            }
                        )
                        
                        progress_tracker.update(batch_id, {"results_count": len(result_data)})
                        
                        return result_data
                        
                    except Exception as classification_error:
                        logging.error(f"Classification failed for batch {batch_id}: {classification_error}")
                        
                        # Save error information
                        output_manager.save_batch_output(
                            batch_id, 
                            [],
                            metadata={
                                "error": str(classification_error),
                                "batch_size": len(intent_batch) if isinstance(intent_batch, list) else 1,
                                "success": False
                            }
                        )
                        
                        progress_tracker.update(batch_id, {"status": "failed"})
                        return []

            # Create tasks for remaining batches
            remaining_tasks = [
                asyncio.create_task(classify_single_batch_with_output(batch_info)) 
                for batch_info in remaining_batches
            ]
            
            try:
                # Process all remaining tasks
                for completed_task in asyncio.as_completed(remaining_tasks):
                    batch_result = await completed_task
                    classification_results.extend(batch_result)
                    
            except Exception as e:
                logging.error(f"Batch classification processing failed: {e}")
                # Safely cancel remaining tasks
                await safe_cancel_tasks(remaining_tasks, self.logger)
                raise
            finally:
                # Ensure all tasks are properly handled and resources cleaned up
                try:
                    # Wait for all remaining tasks to complete or be cancelled
                    await safe_gather_with_cleanup(remaining_tasks, self.logger, return_exceptions=True)
                except Exception as cleanup_error:
                    self.logger.warning(f"⚠️ Error during task cleanup: {cleanup_error}")
                # Force garbage collection to clean up file handles
                import gc
                gc.collect()

        # # Consolidate all outputs to final file using correct method
        # final_output_file = f"{self.output_directory}/subtheme_classification_results_{int(time.time())}.json"
        # consolidated_results = output_manager.consolidate_batch_outputs(final_output_file)
        
        # self.logger.info(f"📁 Consolidated {len(consolidated_results)} results saved to: {final_output_file}")
        
        return classification_results
    
    async def process_subtheme_classification_batches_old(self, intent_batches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process multiple intent batches asynchronously.
        
        Args:
            intent_batches: List of intent batches to process
            
        Returns:
            List of classification results
        """
        classification_results = []
        
        # Use context manager for proper resource cleanup
        with ThreadPoolExecutor(max_workers=self.max_concurrent) as thread_executor:
            concurrency_semaphore = asyncio.Semaphore(self.max_concurrent)

            async def classify_single_batch(intent_batch: Dict[str, Any]) -> List[Dict[str, Any]]:
                async with concurrency_semaphore:
                    try:
                        classification_result = await self.classify_subtheme_intent_batch_async(intent_batch, thread_executor)
                        return classification_result if isinstance(classification_result, list) else [classification_result]
                    except Exception as classification_error:
                        logging.error(f"Classification failed for batch {intent_batch[:3]}: {classification_error}")
                        return []

            # Create tasks with progress tracking
            # classification_tasks = [classify_single_batch(batch) for batch in intent_batches]
            classification_tasks = [asyncio.create_task(classify_single_batch(batch)) for batch in intent_batches]
            
            try:
                for completed_task in tqdm_asyncio.as_completed(classification_tasks, total=len(classification_tasks), desc="Classifying Subthemes and Microthemes."):
                    batch_result = await completed_task
                    classification_results.extend(batch_result)
            except Exception as e:
                logging.error(f"Batch classification processing failed: {e}")
                # Safely cancel remaining tasks
                await safe_cancel_tasks(classification_tasks, self.logger)
                raise
            finally:
                # Ensure all tasks are properly handled and resources cleaned up
                try:
                    # Wait for all remaining tasks to complete or be cancelled
                    await safe_gather_with_cleanup(classification_tasks, self.logger, return_exceptions=True)
                except Exception as cleanup_error:
                    self.logger.warning(f"⚠️ Error during task cleanup: {cleanup_error}")
                # Force garbage collection to clean up file handles
                import gc
                gc.collect()

        return classification_results
        
    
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
        
        self.logger.info(f"Classifying {len(self.unique_intents)} unique intents in {len(intent_batches)} batches")
        self.logger.info(f"Max concurrency: {self.max_concurrent}, Batch size: {self.batch_size}")

        classification_start_time = time.time()
        self.classification_results = await self.process_classification_batches(intent_batches)
        total_classification_time = time.time() - classification_start_time
        
        self.logger.info(f"Completed intent classification in {total_classification_time:.2f} seconds")
        self.logger.info(f"Successfully classified {len(self.classification_results)} batches")
        
        return self.classification_results

    def prepare_data_for_subtheme_classification(self):
        
        if self.classified_theme_intents_df is None:
            raise ValueError("Theme Classification results is empty")

        batched_dicts = []
        
        for theme, group_df in self.classified_theme_intents_df.groupby("theme"):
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
        

    async def classify_subtheme_intents(self) -> List[Dict[str, Any]]:
        """
        Classify all unique Themes using the subthemes taxonomy.
        
        Returns:
            List of classification results
        """
        #create batches for sub_theme and micro_theme processing.
        unique_themes_classification_results = self.prepare_data_for_subtheme_classification() #prepares data from theme classifier output
        
        self.logger.info(f"Max concurrency: {self.max_concurrent}, Batch size: {self.batch_size}")
        
        classification_start_time = time.time()
        self.subtheme_classification_results = await self.process_subtheme_classification_batches(unique_themes_classification_results)
        total_classification_time = time.time() - classification_start_time
        
        self.logger.info(f"Completed subtheme classification in {total_classification_time:.2f} seconds")
        self.logger.info(f"Successfully classified {len(self.subtheme_classification_results)} batches")
        
        return self.subtheme_classification_results
    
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
                        "classification_trace": classification_trace
                    })
                    
            except (json.JSONDecodeError, KeyError, IndexError) as parse_error:
                self.logger.error(f"Failed to parse classification result: {parse_error}")
                continue
        
        self.classified_theme_intents_df = pd.DataFrame(all_classified_data)
        self.logger.info(f"Classified theme intents dataframe height: {len(self.classified_theme_intents_df)}")
        
        # Remove any invalid entries

        self.classified_theme_intents_df = self.classified_theme_intents_df.reset_index().rename(columns={'index': 'index'})
        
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
        theme_rows_before = len(self.classified_theme_intents_df)
        self.classified_theme_intents_df = self.classified_theme_intents_df.merge(
            self.classified_subtheme_intents_df,
            on=["index"],
            how="left"
        )
        if len(self.classified_theme_intents_df) != theme_rows_before:
            self.logger.warning(f"Theme+subtheme join changed row count: {theme_rows_before} -> {len(self.classified_theme_intents_df)}")

        # Deduplicate right side to prevent cartesian product on text-key merge
        rows_before = len(full_intents_df)
        classified_deduped = self.classified_theme_intents_df.drop_duplicates(
            subset=[self.intent_column, self.summary_column], keep="first"
        )
        dedup_dropped = len(self.classified_theme_intents_df) - len(classified_deduped)
        if dedup_dropped > 0:
            self.logger.warning(f"Dropped {dedup_dropped} duplicate (intent, summary) rows from classified data before merge")

        # Merge with classifications
        self.final_merged_df = full_intents_df.merge(
            classified_deduped,
            on=[self.intent_column, self.summary_column],
            how="left"
        )
        if len(self.final_merged_df) != rows_before:
            self.logger.error(f"Row inflation in classification merge: {rows_before} -> {len(self.final_merged_df)}")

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
        
        # Step 3: Classify intents
        await async_retry_with_timeout(
            async_func=lambda: self.classify_theme_intents(),
            max_retries=6,
            timeout_seconds=1800,  # 15 minutes per attempt
            operation_name="theme intents classification",
            logger=self.logger
        )
        
        # Step 4: Parse classification results
        self.parse_theme_classification_results()

        await async_retry_with_timeout(
            async_func=lambda: self.classify_subtheme_intents(),
            max_retries=6,
            timeout_seconds=1800,  # 15 minutes per attempt
            operation_name="subtheme intents classification",
            logger=self.logger
        )

        self.parse_subtheme_classification_results()
        
        # Step 5: Merge with original data
        self.merge_with_original_data(additional_columns)
        
        # Step 6: Save results
        self.save_results(output_file)
        
        self.logger.info("Intent classification pipeline completed successfully!")
        return self.final_merged_df

# Example usage
async def classification_example():
    """Example of how to use the IntentClassifier class."""
    
    classifier = IntentClassifier(
        intents_file='/Users/abhi/projects/auto hlg/Roller Shades/Roller Shades Flow/Intent Extraction Output/remaining_intents_extracted.csv',
        taxonomy_file='/Users/abhi/projects/auto hlg/Roller Shades/Roller Shades Flow/pe_att_2/generated_taxonomy_iteration_2.txt',
        industry="Roller Shades",
        intent_column="intent",
        batch_size=5,
        max_concurrent=10,
        output_file='/Users/abhi/projects/auto hlg/Roller Shades/Roller Shades Flow/Intent Extraction Output/intent classification output/first_classifier_output.csv',
        logger=logging.getLogger("IntentClassifier")
    )
    
    # Run the complete classification pipeline
    final_df = await classifier.run_complete_classification_pipeline(
        additional_columns=["Review", "excerpt", "sentiment", "summary"],
        output_file='/Users/abhi/projects/auto hlg/Roller Shades/Roller Shades Flow/Intent Extraction Output/intent classification output/first_classifier_output.csv'
    )

    classification_summary = classifier.get_classification_summary()
            

    
    print(f"Classification results shape: {final_df.shape}")
    print("\nClassification summary:" , classification_summary)

if __name__ == "__main__":
    # Run the classification example
    asyncio.run(classification_example()) 