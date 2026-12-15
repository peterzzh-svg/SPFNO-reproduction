# Author upload procedure

1. Upload the prepared `SPFNO_assets` directory to Baidu Netdisk, keeping its directory tree and all files.
2. Create a share link and extraction code.
3. Put those values into `configs/assets.json`; retain the manifest and hashes.
4. Test a download from the share and run `python reproduce.py --mode doctor --full-hash --assets-dir PATH`.
5. Update the repository README and manuscript availability statements with the verified links.

The Baidu share is a download channel. Neurocomputing's Option C calls for a relevant research-data repository or an explanation when sharing is impossible; the guide does not explicitly identify Baidu as a substitute for an archival research-data repository. A compact supporting-data deposit package is prepared separately for a repository record if required. No repository DOI or cloud link is invented.
