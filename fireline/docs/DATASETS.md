# Dataset and citation register

| Dataset | Used for | Status in this build | Licence | Citation |
|---|---|---|---|---|
| Copernicus DEM GLO-30 (tile N11 E076) | elevation → slope, aspect, hillshade; travel speed | bundled raw tile + processed grid | Copernicus DEM licence (attribution in README) | ESA / Copernicus, Copernicus DEM GLO-30 |
| ESA WorldCover 10 m 2021 v200 (tile N09E075, AOI clip) | land cover → estimated fuels, non-burnable mask, built-up exposure | bundled clip | CC BY 4.0 | Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo. doi:10.5281/zenodo.7254221 |
| Next Day Wildfire Spread (NDWS) | train/validate/test the spread model (1 km, daily, USA) | downloaded from the Hugging Face xarray mirror; not bundled (1.6 GB) | CC BY 4.0 | Huot, F. et al. (2022). Next Day Wildfire Spread. IEEE TGRS. arXiv:2112.02447 |
| NASA FIRMS VIIRS S-NPP 375 m active fire, standard processing (VIIRS_SNPP_SP), 2013-01 to 2026-09, box 76–77 E, 11–12 N | fire-activity (ignition-proxy) labels + history features | USED: downloaded with the team's MAP_KEY (key not stored); merged CSV (9,904 rows) bundled in data/raw/firms/; trained model + AOI maps bundled | NASA open data policy (no restriction on use; acknowledgement requested) | "We acknowledge the use of data from NASA's Fire Information for Resource Management System (FIRMS) (https://earthdata.nasa.gov/firms), part of NASA's ESDIS." Schroeder, W. et al. (2014) The new VIIRS 375 m active fire detection data product. Remote Sensing of Environment 143:85-96 |
| Copernicus DEM GLO-30 full tile N11 E076 + ESA WorldCover tile N09E075 (window 76–77 E, 11–12 N, read at ~92 m) | static features of the regional fire-activity model | USED: summarised to `data/processed/regional_static.npz` (0.01° grid) | as above | as above |
| ERA5-Land hourly | observed weather for scenarios | adapter-ready (RasterAdapter reads NetCDF); not bundled | CC-BY | Muñoz Sabater, J. (2019). doi:10.24381/cds.e2161bac |
| OpenStreetMap | roads/buildings | not used (no access in build environment); WorldCover built-up used instead | ODbL | © OpenStreetMap contributors |
| WildfireSpreadTS, Canadian Fire Spread Dataset, Sentinel-2, MCD64A1, FSI portal | — | reviewed and not used (size, scope or access); see Phase 1 plan | — | — |

Distinctions kept: FIRMS = active-fire detections (hotspots at overpass time), **not** perimeters, burned area or
verified ignition points. NDWS = daily 1 km fire masks (progression). Burned-area products were not used.

Core vs supplementary: the PDF says organisers provide the core datasets and their use is mandatory. None has been
received yet, so every dataset above is a public **stand-in or supplement**. When organiser data arrives it becomes the
core source (`sources.core_source: organiser`) and these remain supplementary.
