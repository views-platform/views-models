"""Partition bump tooling for VIEWS models.

Usage:
    python -m tools.partitions.bump               # dry run
    python -m tools.partitions.bump --execute      # apply changes

Monthly, after the data store has UCDP's new month:
    python -m tools.partitions.forecast_month             # check only
    python -m tools.partitions.forecast_month --execute   # write the store's last complete month
"""
