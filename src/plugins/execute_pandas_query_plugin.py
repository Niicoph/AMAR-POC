from typing import Annotated
from semantic_kernel.functions import kernel_function
import requests
from os import environ
import logging
from datetime import datetime

# Set up logger for this plugin
logger = logging.getLogger(__name__)


class ExecutePandasQueryPlugin:
    @kernel_function(
        name="execute_pandas_query",
        description="""
        This tool executes a pandas query on the Dataframe.
        Receives a pandas query in a single line without triple backticks
        without assigning to a variable. For example:
        df[(df['Fund'] == 'GIF') & (df['RefDate'] == '2024-12-31') & (df['Datapoint'].str.contains('Shareholder') & df['Datapoint'].str.contains('Equity Ownership %'))]... etc
        Returns a json with the results of the query.
        """,
    )
    def execute_pandas_query(
        self,
        pandas_query: Annotated[
            str, "the raw pandas query in a single line without triple backsticks"
        ],
        target_currency: Annotated[
            str,
            "Is the currency to convert the value to if it's requested by user. Default is USD",
        ] = "USD",
        convert_fx: Annotated[
            bool,
            "this bool is passed wheter or no the results need to be converted. For Datapoints that don't require conversion like equity percentage or such values pass False",
        ] = False,
    ) -> str:
        logger.info("TOOL CALL STARTED: ExecutePandasQuery")
        logger.info(f"  • Query: {pandas_query}")  # Log first 100 chars
        logger.info(f"  • Target Currency: {target_currency}")
        logger.info(f"  • Convert FX: {convert_fx}")

        try:
            # Build full URL from environment variables
            base_url = environ.get("BLANK_CANVAS_BASE_URL")
            endpoint = environ.get("BLANK_CANVAS_ENDPOINT")
            api_key = environ.get("BLANK_CANVAS_API_KEY")

            if not all([base_url, endpoint, api_key]):
                error_msg = "Missing required environment variables: BLANK_CANVAS_BASE_URL, BLANK_CANVAS_ENDPOINT, or BLANK_CANVAS_API_KEY"
                logger.error(error_msg)
                return f"Error: {error_msg}"

            url = f"{base_url}{endpoint}"

            # Normalize quotes: ensure consistent quote usage to avoid syntax errors
            # Replace mixed quotes with escaped versions for safer API transmission
            cleaned_query = pandas_query.replace("'", '"')

            logger.debug(f"Original query: {pandas_query[:150]}...")
            logger.debug(f"Cleaned query: {cleaned_query[:150]}...")

            payload = {
                "query": cleaned_query,
                "target_currency": target_currency,
                "convert_fx": convert_fx,
            }
            headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}

            logger.info(f"MAKING API REQUEST to {url}")

            response = requests.post(url, json=payload, headers=headers, timeout=30)

            logger.info(f"RESPONSE RECEIVED:")
            logger.info(f"  • Status Code: {response.status_code}")

            response.raise_for_status()

            # Parse JSON response
            data = response.json()
            logger.info(
                f"TOOL CALL SUCCESSFUL - Returned {len(data) if isinstance(data, list) else 1} records"
            )

            # Clean the data: Fix repeated currency codes
            # API returns "EUREUREUREUR..." but we want just "EUR"
            if isinstance(data, list):
                for record in data:
                    if "Data Currency" in record and isinstance(
                        record["Data Currency"], str
                    ):
                        currency = record["Data Currency"]
                        # If currency is longer than 3 chars and appears repeated (e.g., "EUREUR...")
                        if len(currency) > 3:
                            # Extract first 3 characters (standard currency code)
                            record["Data Currency"] = currency[:3]
                            logger.debug(
                                f"Cleaned currency: {currency} -> {currency[:3]}"
                            )

            # Return JSON as formatted string for the LLM
            import json

            return json.dumps(data, indent=2)

        except requests.exceptions.Timeout:
            error_msg = "API request timed out after 30 seconds"
            logger.error(error_msg)
            return f"Error: {error_msg}"

        except requests.exceptions.HTTPError as e:
            error_msg = (
                f"HTTP error occurred: {e.response.status_code} - {e.response.text}"
            )
            logger.error(error_msg)
            return f"Error: {error_msg}"

        except requests.exceptions.RequestException as e:
            error_msg = f"Request error occurred: {str(e)}"
            logger.error(error_msg)
            return f"Error: {error_msg}"

        except ValueError as e:
            error_msg = f"Failed to parse JSON response: {str(e)}"
            logger.error(error_msg)
            return f"Error: {error_msg}"

        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            logger.error(error_msg)
            return f"Error: {error_msg}"


# EXAMPLE OF DATA RETURNED FROM THIS API ENDPOINT (AFTER CLEANING)
# Raw API returns repeated currency codes like "EUREUREUREUR..."
# but we clean it to just "EUR" before returning to the LLM
# [
#     {
#         "Name": "Naturgy Energy Group S.A",
#         "Data Currency": "EUR",
#         "Value": 5792835929.0142
#     },
#     {
#         "Name": "Anglian Water Group",
#         "Data Currency": "GBP",
#         "Value": 1134742350.0
#     },
#     {
#         "Name": "Sydney Airport - GIF",
#         "Data Currency": "AUD",
#         "Value": 974505481.16805
#     },
#     {
#         "Name": "Sydney Airport - AIF",
#         "Data Currency": "AUD",
#         "Value": 974505481.16805
#     },
#     {
#         "Name": "Ausgrid",
#         "Data Currency": "AUD",
#         "Value": 931629060.0
#     }
# ]
