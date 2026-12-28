"""
Database initialization for the order management agent.

This module handles database initialization on startup, ensuring the database
schema is created and test data is available when needed.
"""

import logging
from typing import Dict, Any

from postgresql_schema import PostgreSQLSchemaManager, PostgreSQLSchemaError

logger = logging.getLogger(__name__)


class DatabaseInitializationError(Exception):
    """Raised when database initialization fails."""
    pass


class DatabaseInitializer:
    """Handles database initialization on startup."""

    def __init__(self, config_obj=None):
        """
        Initialize the database initializer.

        Args:
            config_obj: Configuration object with database settings
        """
        self.config = config_obj
        self.schema_manager = PostgreSQLSchemaManager(config_obj)

    async def initialize_database(self, include_test_data: bool = True) -> Dict[str, Any]:
        """
        Initialize database schema and data if needed.
        This operation is idempotent - safe to run multiple times.

        Args:
            include_test_data: Whether to insert test data for development

        Returns:
            Dictionary with initialization results

        Raises:
            DatabaseInitializationError: If initialization fails
        """
        initialization_result = {
            'schema_created': False,
            'test_data_inserted': False,
            'verification_passed': False,
            'error': None
        }

        try:
            logger.info("Starting database initialization...")
            await self.schema_manager.initialize()

            initialization_result['schema_created'] = await self.schema_manager.create_schema()

            if include_test_data:
                initialization_result['test_data_inserted'] = await self.schema_manager.insert_test_data()

            try:
                verification_result = await self.schema_manager.verify_schema()
                initialization_result['verification_passed'] = verification_result['schema_valid']
                initialization_result['verification_details'] = verification_result
            except PostgreSQLSchemaError as e:
                # Verification failure is not critical
                logger.warning(f"Schema verification failed: {e}")
                initialization_result['error'] = str(e)

            logger.info("Database initialization completed successfully")
            return initialization_result

        except Exception as e:
            error_msg = f"Database initialization failed: {str(e)}"
            logger.error(error_msg)
            raise DatabaseInitializationError(error_msg) from e

        finally:
            await self.schema_manager.close()
