from importlib.metadata import version

# Read from the installed distribution so pyproject.toml stays the single
# source of truth. Record this alongside any downstream results.
__version__ = version("asoformer")
