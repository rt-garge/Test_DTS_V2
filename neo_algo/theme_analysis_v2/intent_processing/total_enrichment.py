import uuid
import pandas as pd
import os
import json
import logging
import re
from portkey_ai import Portkey
from .portkey_config_constants import PortkeyConfigIDs
from .sampler import StratifiedSampler
from .taxonomy_generator import TaxonomyGeneratorv1
from .taxonomy_merger import TaxonomyMerger
from .intent_classifier_parallel import IntentClassifier
from .shared_http_client import SharedPortkeyClient
from neo_algo.utils.portkey_utils import get_portkey_api_key
from typing import Dict, Any, Union, Optional

class TotalEnrichmentFlow:
    """
    This class takes the NA records (both "NA-Useful" and "NA-Useless") from the classification results and runs generate taxonomy on a seed sample of those intents.
    The NA records are now pre-extracted externally and passed to this flow.
    Once the taxonomy is generated, we need to run a prompt on portkey to get the exclusion taxo, prompt id: pp-taxonomy-e-de343f
    Once the exclusion taxonomy is generated, we need to run another prompt on portkey to get direction on how to enrich the initial taxonomy with the exclusion taxonomy, prompt id: pp-merging-gu-25b7b5
    Based on the instructions we need to run a Merging method to merge the initial taxonomy with the exclusion taxonomy.

    The new enriched taxonomy is then used to classify the inputs [pre-extracted NA records]
    """

    EXCLUSION_PROMPT_ID = "pp-taxonomy-e-de343f"
    MERGING_PROMPT_ID = "pp-merging-gu-25b7b5"
    PORTKEY_API_KEY = get_portkey_api_key()  # Secure: Get from environment variable
    PORTKEY_BASE_URL = "https://api.portkey.ai/v1"

    PORTKEY_CONFIG_ID = PortkeyConfigIDs.GPT_4_1_CONFIG_ID
    MINIMUM_INTENT_CUTOFF = 60  # Only run enrichment if NA intents are below this threshold

    def __init__(self, 
                 input_na_records: pd.DataFrame,
                 temp_na_file: str,
                 initial_taxonomy: str, 
                 taxonomy_file: str,
                 join_col: str,
                 strata_columns: list,
                 main_input_file: str = None,
                 industry: str = "General Industry",
                 output_dir: str = "enrichment_outputs",
                 min_seed_sample: int = 100,
                 max_seed_sample: int = 2000,
                 min_taxo: int = 4,
                 max_taxo: int = 8,
                 dts_trace_id: str = None,
                 logger=None,
                 attempt: int = 1,
                 max_concurrent_classification: int = 100,
                 metadata: Dict[str, Any] = {},
                 shared_client: Optional[SharedPortkeyClient] = None):
        self.input_na_df = input_na_records
        self.initial_taxonomy = initial_taxonomy
        self.taxonomy_file = taxonomy_file
        self.join_col = join_col
        self.main_input_file = main_input_file
        self.strata_columns = strata_columns
        self.industry = industry
        self.output_dir = output_dir
        self.min_seed_sample = min_seed_sample
        self.max_seed_sample = max_seed_sample
        self.min_taxo = min_taxo
        self.max_taxo = max_taxo
        self.logger = logger
        self.attempt = attempt
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Shared HTTP client management
        self.shared_client = shared_client
        self._owns_client = shared_client is None
        
        if self._owns_client:
            # Create our own shared Portkey client if none provided
            self.shared_client = SharedPortkeyClient(
                api_key=self.PORTKEY_API_KEY,
                base_url=self.PORTKEY_BASE_URL,
                config=self.PORTKEY_CONFIG_ID,
                metadata=metadata,
                request_timeout=60000,
            )
        
        # Use the shared Portkey SDK client for synchronous completion calls
        self.portkey_client = self.shared_client.client
        
        self._dts_trace_id = dts_trace_id
        self.total_enrichment_trace_id = str(uuid.uuid4())
        self.max_concurrent_classification = max_concurrent_classification
        self.temp_na_file = temp_na_file
        self.na_records_df = None
        self.metadata = metadata or {}

    def extract_na_records(self, strata_columns: list) -> str:
        self.na_records_df = self.input_na_df[self.input_na_df["theme"] == "NA - Useful"]
        self.strata_columns = strata_columns
        
        # write this to a file with error handling
        try:
            self.na_records_df.to_csv(self.temp_na_file, index=False)
        except OSError as e:
            error_str = str(e).lower()
            if any(pattern in error_str for pattern in ["file name too long", "name too long", "os error 63", "errno 63"]):
                # Use a shorter filename in current directory
                import time
                fallback_file = f"temp_na_{int(time.time())}.csv"
                self.logger.warning(f"Path error ({e}), using fallback: {fallback_file}")
                self.na_records_df.to_csv(fallback_file, index=False)
                self.temp_na_file = fallback_file  # Update the temp file path
            else:
                raise

        # Use StratifiedSampler
        sampler = StratifiedSampler(
            input_df=self.na_records_df,
            strata_columns=strata_columns,
            output_path=os.path.join(self.output_dir, "na_useful_seed_sample.csv"),
            min_sample=self.min_seed_sample,
            max_sample=self.max_seed_sample,
            fraction=0.05, # or as needed
            trace_id=self._dts_trace_id,
            logger=self.logger
        )
        sampler.run_complete_pipeline()
        sampler.save_results()
        return sampler.output_path

    async def generate_taxonomy(self, intents_csv: str) -> str:
        """
        Runs taxonomy generation on the seed sample. Returns path to generated taxonomy file.
        """
        generator = TaxonomyGeneratorv1(
            intents_file=str(intents_csv),  # Convert Path object to string
            min_number=self.min_taxo,
            max_number=self.max_taxo,
            industry=self.industry,
            intent_column="intent",
            output_file=self.taxonomy_file,
            trace_id=self._dts_trace_id,
            logger=self.logger,
            metadata=self.metadata
        )
        # Enrichment cycle uses original prompt IDs — override class-level constants
        generator.MAIN_THEMES_PROMPT_ID = "pp-step-wise-16d15a"
        generator.THEMES_FEEDBACK_PROMPT_ID = "pp-main-theme-ec23b0"
        generator.THEMES_REVIEW_PROMPT_ID = "pp-main-theme-290d58"
        generator.SUBTHEMES_PROMPT_ID = "pp-step-wise-794cf3"
        generator.SUBTHEMES_FEEDBACK_PROMPT_ID = "pp-subtheme-g-7b228a"
        generator.SUBTHEMES_REVIEW_PROMPT_ID = "pp-subtheme-e-d99bff"
        generator.MICROTHEMES_PROMPT_ID = "pp-step-wise-84b450"
        # Enrichment cycle uses OpenAI Assistants API (Threads + Runs), not direct chat
        generator.use_direct_chat_completions = False
        # Enrichment cycle uses original GPT model — recreate client with original virtual key
        generator.shared_portkey_client = SharedPortkeyClient(
            api_key=TaxonomyGeneratorv1.PORTKEY_API_KEY,
            base_url=TaxonomyGeneratorv1.PORTKEY_BASE_URL,
            virtual_key=TaxonomyGeneratorv1.PORTKEY_TAXO_VIRTUAL_KEY
        )
        generator.portkey_client = generator.shared_portkey_client.client
        await generator.run_complete_taxonomy_pipeline(output_file=self.taxonomy_file)
        self.logger.info(f"Generated taxonomy at {self.taxonomy_file}")
        return self.taxonomy_file
    

    @staticmethod
    def extract_json_array(json_str):
        # Find the first '[' and the last ']'
        start = json_str.find('[')
        end = json_str.rfind(']')
        if start == -1 or end == -1:
            raise ValueError("No JSON array found in string")
        return json_str[start:end+1]
    
    def load_taxonomy(self, taxonomy_file: str) -> Dict[str, Any]:
        """
        Load taxonomy structure from JSON file.
        
        Returns:
            Dictionary containing taxonomy structure
        """
        self.logger.info(f"Loading taxonomy from: {taxonomy_file}")
        try:
            with open(str(taxonomy_file), "r", encoding="utf-8") as f:  # Convert Path object to string
                taxonomy_dict = json.load(f)
            self.logger.info(f"Successfully loaded taxonomy structure")

            taxonomy = taxonomy_dict["themes"]
            if isinstance(taxonomy, str):
                taxonomy_clean = self.extract_json_array(taxonomy)
                taxonomy_clean = re.sub(r',(\s*[}\]])', r'\1', taxonomy_clean)  # Remove trailing commas if needed
                taxonomy = json.loads(taxonomy_clean)
        
            return taxonomy
        except (json.JSONDecodeError, FileNotFoundError) as e:
            self.logger.error(f"Error loading taxonomy file {taxonomy_file}: {e}")
            raise

    def _parse_json_response(self, content: Union[str, Dict], fallback_key: str = "result"):
        """
        Optimized JSON parsing with robust error handling and content extraction.
        
        Args:
            content (str | dict): The JSON content to parse.
            fallback_key (str): The key to extract from the parsed JSON if it exists (default: "result").
        
        Returns:
            dict | any | str: The parsed JSON content or fallback content if parse fails.
        """
        def clean_content(text: str) -> str:
            """Helper to clean markdown and whitespace from content."""
            if not isinstance(text, str):
                return str(text)
            text = re.sub(r'```(?:json)?\s*|\s*```', '', text)
            return text.strip()

        try:
            # If already a dict
            if isinstance(content, dict):
                return content.get(fallback_key, content)

            cleaned_content = clean_content(content)

            # First, try direct parse
            try:
                parsed = json.loads(cleaned_content)
                return parsed.get(fallback_key, parsed) if isinstance(parsed, dict) else parsed

            except json.JSONDecodeError as e:
                self.logger.error(f"JSON parsing failed: {str(e)}")
                self.logger.error(f"Content causing error: {cleaned_content[:500]}...")
                
                # Fallback: Try to find a valid array or object in the string
                match = re.search(r'(\[\s*\{.*?\}\s*\]|\{\s*.*?\})', cleaned_content, re.DOTALL)
                if match:
                    potential_json = match.group(1)
                    try:
                        parsed = json.loads(potential_json)
                        return parsed.get(fallback_key, parsed) if isinstance(parsed, dict) else parsed
                    except json.JSONDecodeError as e2:
                        self.logger.error(f"Fallback JSON parsing also failed: {str(e2)}")
                        return {"error": f"JSON parsing failed: {str(e)}", "fallback": True}

                return {"error": f"No valid JSON object or array found: {str(e)}", "fallback": True}

        except Exception as e:
            self.logger.error(f"Failed to parse JSON: {str(e)}. Content type: {type(content)}. Returning error dict.")
            return {"error": f"Unexpected error during JSON parsing: {str(e)}", "fallback": True}    


    def get_exclusion_taxonomy(self, taxonomy_file: str) -> dict:
        """
        Calls Portkey with the exclusion taxonomy prompt. Returns the exclusion taxonomy as dict.
        """
        self.logger.info("Calling Portkey API for exclusion taxonomy...")
        try:
            # Combine trace metadata with workflow metadata
            combined_metadata = {
                "_dts_trace_id": self._dts_trace_id,
                "_total_enrichment_trace_id": self.total_enrichment_trace_id,
                **self.metadata
            }
            
            completion = self.portkey_client.with_options(
                metadata=combined_metadata
            ).prompts.completions.create(
                prompt_id=self.EXCLUSION_PROMPT_ID,
                variables={
                    "taxo_1": json.dumps(self.load_taxonomy(self.initial_taxonomy), separators=(',', ':')),
                    "taxo_2": json.dumps(self.load_taxonomy(taxonomy_file), separators=(',', ':')),
                    "industry": self.industry
                }
            )   
            
            # Check if API response indicates an error
            if isinstance(completion, dict) and "status" in completion and completion["status"] == "failure":
                self.logger.error(f"Portkey API returned error: {completion}")
                return {"error": completion.get("message", "Unknown API error"), "fallback": True}
            
            self.logger.info(f"Exclusion taxonomy completion: {completion['choices'][0]}")
            
            # Safely extract content from API response with error handling
            try:
                exclusion_content = completion["choices"][0].message.content
            except (KeyError, IndexError, TypeError) as e:
                self.logger.error(f"Error accessing API response structure: {e}")
                self.logger.error(f"API response structure: {completion}")
                exclusion_content = "{\"error\": \"Failed to extract content from API response\"}"

            exclusion_taxonomy = self._parse_json_response(exclusion_content, "result")
                        
            out_path = os.path.join(self.output_dir, "exclusion_taxonomy.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(exclusion_taxonomy, f, indent=2)
            self.logger.info(f"Exclusion taxonomy saved to {out_path}")
            return exclusion_taxonomy
            
        except Exception as e:
            self.logger.error(f"Error calling Portkey API for exclusion taxonomy: {str(e)}")
            return {"error": str(e), "fallback": True}

    def get_merging_instructions(self, exclusion_taxonomy: dict) -> dict:
        """
        Calls Portkey with the merging prompt. Returns merging instructions as dict.
        """
        try:
            initial_taxonomy = self.load_taxonomy(self.initial_taxonomy)            
        except Exception as load_err:
            self.logger.error(f"Error preparing variables for merging instructions: {str(load_err)}")
            return {"error": f"Error preparing variables: {str(load_err)}", "fallback": True}
        
        self.logger.info("Calling Portkey API for merging instructions...")
        try:
            # Combine trace metadata with workflow metadata  
            combined_metadata = {
                "_dts_trace_id": self._dts_trace_id,
                "_total_enrichment_trace_id": self.total_enrichment_trace_id,
                **self.metadata
            }
            
            completion = self.portkey_client.with_options(
                metadata=combined_metadata
            ).prompts.completions.create(
                prompt_id=self.MERGING_PROMPT_ID,
                variables={
                "taxo_1": json.dumps(initial_taxonomy, separators=(',', ':')),
                "taxo_2": json.dumps(exclusion_taxonomy, separators=(',', ':')),
                "industry": self.industry
            }
            )
            
            # Safely extract content from API response with error handling
            try:
                merging_content = completion["choices"][0].message.content
            except (KeyError, IndexError, TypeError) as e:
                self.logger.error(f"Error accessing API response structure: {e}")
                self.logger.error(f"API response structure: {completion}")
                merging_content = "{\"error\": \"Failed to extract content from API response\"}"
                        
            merging_instructions = self._parse_json_response(merging_content, "result")
            
            
            out_path = os.path.join(self.output_dir, "merging_instructions.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(merging_instructions, f, indent=2)
            self.logger.info(f"Merging instructions saved to {out_path}")
            return merging_instructions
            
        except Exception as e:
            self.logger.error(f"Error calling Portkey API for merging instructions: {str(e)}")
            return {"error": str(e), "fallback": True}

    def merge_taxonomies(self, initial_taxonomy: dict, exclusion_taxonomy: dict, merging_instructions: dict) -> dict:
        """
        Merges the initial and exclusion taxonomies based on instructions using TaxonomyMerger class.
        Returns the merged taxonomy as dict.
        """
        try:
            # The taxonomies are expected to be lists of themes
            taxo1 = initial_taxonomy if isinstance(initial_taxonomy, list) else initial_taxonomy.get("themes", [])
            
            # Handle fallback case for exclusion taxonomy
            if exclusion_taxonomy.get("fallback", False):
                taxo2 = []
                self.logger.info("Using fallback approach for exclusion taxonomy (empty list)")
            else:
                taxo2 = exclusion_taxonomy if isinstance(exclusion_taxonomy, list) else exclusion_taxonomy.get("results", [])
            
            # Handle fallback case for merging instructions
            if merging_instructions.get("fallback", False):
                instructions = []
                self.logger.info("Using fallback approach for merging instructions (empty list)")
            else:
                instructions = merging_instructions if isinstance(merging_instructions, list) else merging_instructions.get("results", [])
            
            merger = TaxonomyMerger(taxo1, taxo2, instructions)
            merged = merger.merge()
            
            out_path = os.path.join(self.output_dir, "enriched_taxonomy.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(merged, f, indent=2)
            self.logger.info(f"Merged taxonomy saved to {out_path}")
            return merged
            
        except Exception as e:
            self.logger.error(f"Taxonomy merging failed: {str(e)}")
            self.logger.info("Using initial taxonomy as fallback")
            
            # Fallback: return the initial taxonomy
            fallback_taxonomy = initial_taxonomy
            out_path = os.path.join(self.output_dir, "enriched_taxonomy.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(fallback_taxonomy, f, indent=2)
            self.logger.info(f"Fallback taxonomy saved to {out_path}")
            return fallback_taxonomy

    async def classify_with_enriched_taxonomy(self, enriched_taxonomy_file: str, intents_file: str) -> tuple[pd.DataFrame, str]:
        """
        Classifies the original unclassified intents using the enriched taxonomy.
        Returns path to classified output.
        """
        classified_out = os.path.join(self.output_dir, "classified_with_enriched_taxonomy.csv")
        classifier = IntentClassifier(
            intents_file=str(intents_file),  # Convert Path object to string
            taxonomy_file=str(enriched_taxonomy_file),  # Convert Path object to string
            industry=self.industry,
            intent_column="intent",
            batch_size=10,
            max_concurrent=self.max_concurrent_classification,
            output_file=classified_out,
            output_directory=self.output_dir,
            logger=self.logger,
            shared_client=self.shared_client,  # 🚀 Pass shared client
            metadata=self.metadata,
        )
        await classifier.run_complete_classification_pipeline(output_file=classified_out, 
                                                              additional_columns=["Review", "excerpt", "sentiment", "summary"])
        self.logger.info(f"Classified intents saved to {classified_out}")
        
        # Load the classified output and replace NA values
        try:
            df = pd.read_csv(classified_out)
            df["theme"] = df["theme"].apply(lambda x: "NA - Useful" if x == "NA" else x)
            try:
                df.to_csv(classified_out, index=False)
            except OSError as e:
                error_str = str(e).lower()
                if any(pattern in error_str for pattern in ["file name too long", "name too long", "os error 63", "errno 63"]):
                    # Use a shorter filename in current directory
                    import time
                    fallback_file = f"classified_out_{int(time.time())}.csv"
                    self.logger.warning(f"Path error writing to {classified_out} ({e}), using fallback: {fallback_file}")
                    df.to_csv(fallback_file, index=False)
                    classified_out = fallback_file  # Update the output file path
                else:
                    raise
            self.logger.info(f"Updated classified output with 'NA - Useful' replacements in {classified_out}")
        except Exception as e:
            self.logger.error(f"Error updating NA values in classified output: {str(e)}")
            raise
        return df, classified_out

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

    async def run_flow(self):
        try:
            # 1. Extract NA records (both NA-Useful and NA-Useless)
            self.logger.info("Step 1: Extracting NA records...")
            seed_csv = self.extract_na_records(self.strata_columns)

            # 2. Generate taxonomy
            self.logger.info("Step 2: Generating taxonomy from seed...")
            taxonomy_file = await self.generate_taxonomy(seed_csv)
            
            # 3. Get exclusion taxonomy
            self.logger.info("Step 3: Getting exclusion taxonomy...")
            exclusion_taxonomy = self.get_exclusion_taxonomy(taxonomy_file)
            
            # 4. Get merging instructions
            self.logger.info("Step 4: Getting merging instructions...")
            merging_instructions = self.get_merging_instructions(exclusion_taxonomy)
                        
            # 5. Merge taxonomies
            self.logger.info("Step 5: Merging taxonomies...")
            enriched_taxonomy = self.merge_taxonomies(self.load_taxonomy(self.initial_taxonomy), exclusion_taxonomy, merging_instructions)
            enriched_taxonomy_file = os.path.join(self.output_dir, "enriched_taxonomy.json")
            
            # 6. Classify with enriched taxonomy
            self.logger.info("Step 6: Classifying with enriched taxonomy...")
            df, classified_out = await self.classify_with_enriched_taxonomy(enriched_taxonomy_file, self.temp_na_file)

            # 7. Merge the classified output with the input NA records
            # Columns you expect updated from `df`
            columns_to_update = ["theme", "subtheme", "microtheme", "Review", "excerpt", "sentiment", "summary", "seed"]

            self.logger.info(f"Attempt {self.attempt}, Input NA records: {len(self.input_na_df)}")
            self.logger.info(f"Attempt {self.attempt}, Classified output: {len(df)}")

            # Deduplicate the classified output to avoid cartesian product in join
            df_dedup = df.drop_duplicates(subset=["intent"], keep="first")
            self.logger.info(f"Attempt {self.attempt}, Deduplicated classified output: {len(df_dedup)}")

            # 1. Left join with suffix to avoid overwriting
            joined_df = self.input_na_df.merge(df_dedup, on="intent", how="left", suffixes=('', f"_total_{self.attempt}"))

            # 2. For each column, use updated value if available, else fallback
            for col in columns_to_update:
                new_col = f"{col}_total_{self.attempt}"
                if new_col in joined_df.columns:
                    joined_df[col] = joined_df[new_col].fillna(joined_df[col])
                # If the new column doesn't exist, keep the original

            # 3. Drop the _new columns
            cols_to_drop = [f"{col}_total_{self.attempt}" for col in columns_to_update if f"{col}_total_{self.attempt}" in joined_df.columns]
            if cols_to_drop:
                joined_df = joined_df.drop(columns=cols_to_drop)

            self.logger.info(f"Attempt {self.attempt}, Joined output: {len(joined_df)}")
            file_name = os.path.join(self.output_dir, f"enriched_{self.attempt}.csv")
            self.logger.info(f"Writing output to: {file_name}")
            
            try:
                joined_df.to_csv(file_name, index=False)
            except OSError as e:
                error_str = str(e).lower()
                if any(pattern in error_str for pattern in ["file name too long", "name too long", "os error 63", "errno 63"]):
                    # Fallback to current directory with shorter name
                    fallback_name = f"enriched_{self.attempt}.csv"
                    self.logger.warning(f"Path error ({e}), using fallback: {fallback_name}")
                    try:
                        joined_df.to_csv(fallback_name, index=False)
                    except Exception as fallback_error:
                        # Final fallback - use timestamp to ensure uniqueness
                        import time
                        final_fallback = f"enriched_{int(time.time())}.csv"
                        self.logger.error(f"Fallback also failed ({fallback_error}), using final fallback: {final_fallback}")
                        joined_df.to_csv(final_fallback, index=False)
                else:
                    raise

            self.logger.info("Total enrichment flow completed successfully!")
            return joined_df, classified_out, enriched_taxonomy_file

            
        except Exception as e:
            self.logger.error(f"Total enrichment flow failed: {str(e)}")
            raise
        finally:
            # Cleanup shared client if we own it
            await self.cleanup()

    


if __name__ == "__main__":
    import asyncio
    import logging

    # Set up logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Example usage
    async def main():
        enrichment = TotalEnrichmentFlow(
            input_na_records='/Users/abhi/projects/auto hlg/Roller Shades/Roller Shades Flow/Intent Extraction Output/Total Enrichment/NA_USEFUL.csv',
            temp_na_file='/Users/abhi/projects/auto hlg/Roller Shades/Roller Shades Flow/Intent Extraction Output/Total Enrichment/NA_USEFUL.csv',
            main_input_file='/Users/abhi/projects/auto hlg/Roller Shades/Roller Shades Flow/Intent Extraction Output/final_output/unclassified_classification_results.csv',
            initial_taxonomy='/Users/abhi/projects/auto hlg/Roller Shades/Roller Shades Flow/old/pe_att_2/generated_taxonomy_iteration_2.txt',
            taxonomy_file='/Users/abhi/projects/auto hlg/Roller Shades/Roller Shades Flow/Intent Extraction Output/Total Enrichment/enriched_taxo.json',
            join_col="Review",  # column containing the text to analyze
            strata_columns=[],  # example strata columns
            industry="Roller Shades",
            output_dir='/Users/abhi/projects/auto hlg/Roller Shades/Roller Shades Flow/Intent Extraction Output/Total Enrichment',
            min_taxo=4,
            max_taxo=8,
            dts_trace_id=None,
            logger=logger
        )
        
        await enrichment.run_flow()

    # Run the async main function
    asyncio.run(main())

    

