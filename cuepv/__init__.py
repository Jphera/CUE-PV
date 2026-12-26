"""CUE-PV (Co-evolving Urban Energy and Photovoltaics): core methods.

Modules
-------
pv            hourly rooftop PV generation and module technology
metrics       rooftop PV share, logarithmic changes, attribution to four drivers
generator     building-by-building future-city generator
transfer      transfer of city-scale responses to other cities, warming-equivalent growth
uncertainty   Monte Carlo propagation for the four drivers and for the transfer
reweighting   comparison of building-resolved results with reweighting of today's building types
evaluation    held-out tests, load-temperature fits, PV yield chain
"""
__version__ = "4.0.0"
