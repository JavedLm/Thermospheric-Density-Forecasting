# Data, reference artifacts, and licenses
## Required raw inputs
Place the inputs under the supplied data root:
- CHAMP_data_v02/CH_DNS_ACC_YYYY-MM_v02.zip
- drivers_raw/Kp_ap_Ap_SN_F107_since_1932.txt
- drivers_raw/omni2_2000.dat through omni2_2010.dat
The configured supplied CHAMP copy lacks March-June 2005. Do not silently replace that gap with interpolated observations.
## Sources
- TU Delft thermosphere products: https://thermosphere.tudelft.nl/
- GFZ indices: https://kp.gfz.de/en/data
- Kp data publication: https://doi.org/10.5880/Kp.0001
- Kp description: https://doi.org/10.1029/2020SW002641
- F10.7 description: https://doi.org/10.1002/swe.20064
- NASA OMNI format: https://omniweb.gsfc.nasa.gov/html/ow_data.html
- Kyoto Dst: https://wdc.kugi.kyoto-u.ac.jp/dstdir/
- pymsis: https://github.com/SWxTREC/pymsis
Record the exact provider product/version citations accompanying your files.
## Reference bundle
The reference-verification commands require the archived processed tables, model metadata, predictions, and other registered reference artifacts. These are not all included in the Git source repository.
The optional reference ZIP preserves their paths underneath CHAMP_Dataset. Extract it into the same data-root layout as the raw inputs.
It does not include the CHAMP raw archives or original raw driver downloads.
Only load serialized model files from a trusted source. Checksums establish integrity relative to a manifest, not that an unknown pickle is safe.
Without access to the reference artifacts, do not claim that the reference verification commands can run using raw data alone.
## Licensing
CHAMP headers specify CC BY 4.0. Preserve attribution and consult the complete distribution terms.
GFZ's combined raw file includes sunspot data with separate CC BY-NC terms. The project does not use or export the sunspot column.
Review the terms of every provider before redistributing derived tables or a reference bundle. Obtain any required supervisor/institutional approval. Creating a private ZIP is not permission to publish it.
Scientific-package licenses remain separate. The finalization script does not choose a license for your own code.
