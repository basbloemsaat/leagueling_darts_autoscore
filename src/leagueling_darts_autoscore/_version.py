from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("leagueling_darts_autoscore")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "0+unknown"
