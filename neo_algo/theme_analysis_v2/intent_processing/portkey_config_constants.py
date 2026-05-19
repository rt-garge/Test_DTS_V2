"""
Portkey Configuration Constants

This file contains all Portkey config IDs used across the theme_analysis_v2 module.
Each config ID corresponds to a specific model configuration in Portkey that routes
requests to Azure OpenAI with fallback to OpenAI.

Instructions:
1. Create configs in Portkey UI portal for each model
2. Update the config IDs below with the actual IDs from Portkey
3. The config should route to Azure OpenAI first, then fallback to OpenAI

Config Structure (for reference):
{
    "cache": {
        "mode": "simple",
        "max_age": 2600000
    },
    "strategy": {
        "retry": {
            "attempts": 5
        },
        "mode": "fallback",
        "on_status_codes": [429, 500, 408, 503]
    },
    "targets": [
        {
            "virtual_key": "AZURE_OPENAI_VIRTUAL_KEY",
            "override_params": {
                "model": "MODEL_NAME"
            }
        },
        {
            "virtual_key": "OPENAI_VIRTUAL_KEY"
        }
    ]
}
"""

class PortkeyConfigIDs:
    """
    Portkey config IDs for different models.
    Each config handles routing to Azure OpenAI with OpenAI fallback.
    """
    
    GPT_4_1_CONFIG_ID = "pc-workfl-a854e5"
    GPT_4_1_MINI_CONFIG_ID = "pc-workfl-780dfd"
    GPT_5_CONFIG_ID = "pc-workfl-4cd464"
    GPT_O3_MINI_CONFIG_ID = "pc-workfl-7d901f"
    GPT_GENERIC_CONFIG_ID = "pc-workfl-5df673"
    CLAUDE_OPUS_TAXO_CONFIG_ID = "pc-new-dt-b8d30f"  # Seed taxonomy cycle — Claude Opus 4.6

    model_config_map = {
            "gpt-4.1": GPT_4_1_CONFIG_ID,
            "gpt-4.1-mini": GPT_4_1_MINI_CONFIG_ID,
            "gpt-5": GPT_5_CONFIG_ID,
            "gpt-o3-mini": GPT_O3_MINI_CONFIG_ID,
            "gpt-generic": GPT_GENERIC_CONFIG_ID,
        }
    
    @classmethod
    def get_config_id_for_model(cls, model_name: str) -> str:
        """
        Get the appropriate config ID for a given model name.
        
        Args:
            model_name: The model name (e.g., "gpt-4.1", "gpt-4o")
            
        Returns:
            The config ID for that model
            
        Raises:
            ValueError: If model name is not recognized
        """
        
        
        config_id = cls.model_config_map.get(model_name)
        if not config_id:
            raise ValueError(
                f"No config ID found for model: {model_name}. "
                f"Available models: {list(cls.model_config_map.keys())}"
            )
        
        if "TO_BE_REPLACED" in config_id:
            raise ValueError(
                f"Config ID for model '{model_name}' has not been set yet. "
                f"Please update {__file__} with the actual config ID from Portkey UI."
            )
        
        return config_id
    
    @classmethod
    def get_all_config_ids(cls) -> dict:
        """
        Get all configured config IDs.
        
        Returns:
            Dictionary mapping model names to config IDs
        """
        return cls.model_config_map
