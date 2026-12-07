from alembic import context
from sqlalchemy import create_engine, pool
from sqlalchemy.exc import OperationalError

from structo_db import db, postgres_url


def migrate(connection):
    context.configure(connection=connection, target_metadata=db.metadata)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    context.configure(dialect_name="postgresql", target_metadata=db.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    provided_connection = context.config.attributes.get("connection")
    if provided_connection is not None:
        migrate(provided_connection)
    else:
        engine = create_engine(postgres_url(), poolclass=pool.NullPool, hide_parameters=True)
        try:
            with engine.connect() as connection:
                migrate(connection)
        except OperationalError:
            raise RuntimeError("PostgreSQL operation failed. Check the local database and credentials.") from None
        finally:
            engine.dispose()
