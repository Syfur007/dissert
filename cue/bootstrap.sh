set -eu
curl -fsSL https://raw.githubusercontent.com/SLDGroup/MK-UNet/2fa8b230a057602539af7655203ad434bf56a5b6/mkunet_network.py -o backbone.tmp
echo 'b9ba5ade1b116aef3a40ca35d756dcc15de9336c743a2022f90475bd4dec7031  backbone.tmp' | sha256sum -c -
mv backbone.tmp mkunet_network.py
if [ "${1:-}" = "--model-only" ]; then exit 0; fi
mkdir -p manifests analysis
echo 'c76eafae71960364b647442d3d620b9312d201059a712d257fa55e652ac45386  /tmp/clinic.zip' | sha256sum -c -
python index.py
python review.py
python lock.py
