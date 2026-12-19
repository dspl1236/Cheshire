#!/usr/bin/env bash
# Cheshire: pair a Meshroom 2023.3 or 2025.1 Linux bundle with a Cheshire AliceVision bundle (HIP or CUDA).
#
# Meshroom runs its nodes as aliceVision_* executables from <Meshroom>/aliceVision/bin. Nine of
# them get the Cheshire treatment when the bundle carries them: PrepareDenseScene,
# FeatureExtraction, ImageMatching, FeatureMatching, StructureFromMotion, DepthMap, DepthMapFilter,
# Meshing and Texturing. Each becomes a wrapper that execs the Cheshire build with the bundle's
# libraries in front when the bundle matches the card (a CUDA bundle with an NVIDIA card that
# answers nvidia-smi, an HIP bundle without one), or Meshroom's own binary (kept as <name>.cuda)
# otherwise: the choice is made per run, so a node that swaps cards needs no re-pairing, and
# CHESHIRE_BACKEND forces it. On a Meshroom that ships upstream's new SfM pipeline (2025.1's
# Photogrammetry Experimental) eight more are paired (after 0.3.9): TracksBuilding,
# RelativePoseEstimating, SfMBootStrapping, SfMExpanding, SfMTransform, SfMColorizing,
# IntrinsicsTransforming and ExportImages. The nodes Cheshire does not carry - CameraInit,
# MeshFiltering, Publish - keep running from the Meshroom bundle unchanged. `--unpair` restores.
#
# (Until v0.3.0 this header said two nodes and named meshing and texturing as staying on Meshroom's
# side; the body has paired seven since v0.2.9.)
#
#   meshroom-pair.sh <Meshroom dir> [<cheshire bundle dir>]      # default bundle: ~/apps/cheshire/bundle
#   meshroom-pair.sh <Meshroom dir> <cheshire bundle dir> --check  # only report compatibility, change nothing
#   meshroom-pair.sh <Meshroom dir> --unpair
#
# Before a node is paired, the options Meshroom's own binary takes are compared with the bundle's
# (compatible() below): a Meshroom newer than the bundle passes options the bundle does not know, and
# that node is then left to Meshroom instead of failing mid-job.
#
# The Meshroom 2023.3 DepthMap node's command line is accepted by the newer AliceVision the HIP
# build is based on except --sgmFilteringAxes, which upstream removed (YX is the only behaviour
# now, and the one docs/04-validation.md validates); the wrapper drops it. FeatureMatching's
# --rangeStart/--rangeSize are accepted by the Cheshire build directly.
set -euo pipefail
MESHROOM="${1:?Meshroom directory (e.g. ~/apps/Meshroom-2023.3.0)}"
# EXTERNAL CONTRACT - the photogrammetry node reads what this script writes.
# ~/bin/reconstruct and the job runner's app.py both resolve the live bundle from the wrapper
# below rather than guessing a path, because a stale bundle directory can exist beside the
# live one. Three things are load-bearing outside this repository, and none of them fail
# loudly if they change:
#   1. the wrapper contains a line matching ^export ALICEVISION_ROOT="..."$
#      -> change it and the bundle resolves empty: reconstruct refuses, the GUI says
#         "not paired"
#   2. pairing leaves the original binary as <name>.cuda
#      -> change it and paired nodes report themselves unpaired
#   3. libpopsift.so and libaliceVision_feature.so both sit in $BUNDLE/lib/
#      -> change it and feature extraction silently drops to the CPU
# If you restructure the wrapper or the bundle layout, say so in the same commit.
BIN="$MESHROOM/aliceVision/bin"
[ -d "$BIN" ] || { echo "$BIN not found: is $MESHROOM a Meshroom 2023.3 or 2025.1 Linux bundle?"; exit 1; }
# Both directories are written into the wrappers, and Meshroom runs a node from its cache folder, so a relative
# path given here pointed nowhere once a node ran (issue #9); the bundle is made absolute the same way below.
# Logical pwd keeps a symlinked path as given. meshroom-pair.cmd has always resolved its own.
MESHROOM=$(cd "$MESHROOM" && pwd); BIN="$MESHROOM/aliceVision/bin"

# Meshroom 2025.1 and later (0.3.9): the "Photogrammetry Fast Ransac" and "Photogrammetry Draft Fast Ransac"
# pipeline templates. 2025.1 raised FeatureMatching's maxIteration (2048 in 2023.3) and StructureFromMotion's
# localizerEstimatorMaxIterations (4096) to 50000; on the sets measured (docs/04, 0.3.6 and 0.3.9) that
# verifies more weak pairs and places no more views, for minutes of matching. The paired nodes keep
# Meshroom's defaults, so Meshroom's own templates give what a stock run gives; these are the opt-in: the
# installed Photogrammetry and Draft templates, each written as the stock file plus two lines - the
# 2023.3 value as the first input of the FeatureMatching and of the StructureFromMotion node, indented like
# their neighbours, with the stock line endings - and checked to parse as the stock graph plus those two
# values. Upstream's new SfM pipeline (2025.1's Photogrammetry Experimental, the nightly's Photogrammetry)
# has SfMExpanding instead of StructureFromMotion, with the same localizerEstimatorMaxIterations for its
# resection: such a graph gets the 4096 there, and Photogrammetry Experimental gets a copy too (after
# 0.3.9); a Meshroom without that template is told so. Meshroom labels a template by splitting its
# file name at capitals. The Windows pairing writes the same files (scripts/windows/meshroom-templates.ps1).
# 2023.3 keeps its templates in lib/meshroom/pipelines and already runs these counts; a template whose
# graph is not the expected shape is skipped, not guessed at; a file of the same name that does not carry
# both values is the user's and is left alone.
fast_ransac_templates() {  # install|remove
  if ! command -v python3 >/dev/null 2>&1; then echo "python3 not found: Fast Ransac templates not handled"; return 0; fi
  python3 - "$MESHROOM/aliceVision/share/meshroom" "$1" <<'PY'
import json, os, re, sys
d, mode = sys.argv[1], sys.argv[2]
variants = [("photogrammetry", "photogrammetryFastRansac"), ("photogrammetryDraft", "photogrammetryDraftFastRansac"),
            ("photogrammetryExperimental", "photogrammetryExperimentalFastRansac"),
            ("photogrammetryLegacy", "photogrammetryLegacyFastRansac")]
# Meshroom 2026.1 serializes its templates as .mgt (a nodeDescriptions header, the same graph); earlier ones as .mg.
# A template's copy keeps the stock file's extension.
def ext_of(stock_name):
    for e in (".mgt", ".mg"):
        if os.path.isfile(os.path.join(d, stock_name + e)):
            return e
    return None
# each value goes to the one node of its types (the SfM node is one or the other)
sets = [(("FeatureMatching",), "maxIteration", 2048), (("StructureFromMotion", "SfMExpanding"), "localizerEstimatorMaxIterations", 4096)]

def ours(path):
    """one of our names carrying both values as whole numbers (a substring test took "maxIteration": 20480 for
    ours); read as bytes, so a user's file in another encoding is theirs rather than the end of the run"""
    if not os.path.isfile(path):
        return False
    with open(path, "rb") as f:
        t = f.read()
    return (re.search(rb'"maxIteration": 2048(?![0-9.eE])', t) is not None
            and re.search(rb'"localizerEstimatorMaxIterations": 4096(?![0-9.eE])', t) is not None)

def label(name):
    return " ".join(re.findall("[A-Z][^A-Z]*", name[0].upper() + name[1:]))

def add_input(text, eol, node_type, name, value):
    """`"<name>": <value>,` as the first entry of the inputs of the one node of that type; None otherwise"""
    tag = f'"nodeType": "{node_type}",'
    i = text.find(tag)
    if i < 0 or text.find(tag, i + 1) >= 0:
        return None
    opening = '"inputs": {' + eol
    j = text.find(opening, i)
    nxt = text.find('"nodeType":', i + len(tag))
    if j < 0 or 0 <= nxt < j:
        return None
    line_start = text.rfind(eol, 0, j) + len(eol)
    indent = text[line_start:j] + "    "
    k = j + len(opening)
    return text[:k] + f'{indent}"{name}": {value},' + eol + text[k:]

if mode == "remove":
    for _, name in variants:
        for e in (".mg", ".mgt"):
            p = os.path.join(d, name + e)
            if ours(p):
                os.remove(p)
                print(f"removed the pipeline template {name}{e}")
    sys.exit(0)
if ext_of("photogrammetry") is None:
    print("no aliceVision/share/meshroom/photogrammetry.mg: not Meshroom 2025.1 or later (2023.3 already runs 2048/4096), no Fast Ransac template written")
    sys.exit(0)
# 2025.1 ships photogrammetryExperimental, 2026.1 photogrammetryLegacy (2025.1's new chain renamed and the old one
# kept); either one missing is the other Meshroom, not news
one_of = ("photogrammetryExperimental", "photogrammetryLegacy")
for stock_name, name in variants:
    ext = ext_of(stock_name)
    if ext is None:
        if stock_name not in one_of:
            print(f"no {stock_name}.mg in {d}: {name}.mg not written")
        continue
    src, dst = os.path.join(d, stock_name + ext), os.path.join(d, name + ext)
    if os.path.exists(dst) and not ours(dst):
        print(f"{name}{ext} exists and is not Cheshire's: left alone")
        continue
    try:
        with open(src, "rb") as f:
            # bytes, so the line endings are the stock file's; a BOM is dropped, as .NET's ReadAllText drops it
            text = f.read().decode("utf-8-sig")
        stock = json.loads(text)
    except (ValueError, RecursionError):  # UnicodeDecodeError is a ValueError; RecursionError: nesting too deep
        print(f"{stock_name}{ext} does not parse as JSON: {name}{ext} not written")
        continue
    eol = "\r\n" if "\r\n" in text else "\n"
    # why: "shape", or the node type whose text is not laid out as expected; types: the node type each value went to
    new, why, types = text, None, {}
    graph = stock.get("graph") if isinstance(stock, dict) else None
    if not isinstance(graph, dict):
        why = "shape"
    for node_types, inp, value in ([] if why else sets):
        nodes = [n for n in graph.values() if isinstance(n, dict) and isinstance(n.get("nodeType"), str) and n["nodeType"] in node_types]
        # inputs absent or null: nothing set (the text insertion then finds no inputs and says so); anything but an
        # object, or the input already there under any case (the ps1's parser refuses two keys differing only in
        # case): not the graph this expects
        inputs = nodes[0].get("inputs") if len(nodes) == 1 else None
        if len(nodes) != 1 or (inputs is not None and (not isinstance(inputs, dict) or any(k.lower() == inp.lower() for k in inputs))):
            why = "shape"
            break
        types[inp] = nodes[0]["nodeType"]
        new = add_input(new, eol, types[inp], inp, value)
        if new is None:
            why = types[inp]
            break
    if why == "shape":
        print(f"{stock_name}{ext} is not the graph this expects (one FeatureMatching, one StructureFromMotion or SfMExpanding, neither value set): {name}{ext} not written")
        continue
    if why:
        print(f'{stock_name}{ext}: its {why} node is not laid out as this expects (its "nodeType" line, then "inputs": {{ ending a line): {name}{ext} not written')
        continue
    # the result must parse, carry both values, and be the stock graph otherwise; anything that raises here (an
    # inputs object the insertion broke) is the same verdict, not the end of the run
    try:
        graph, ok = json.loads(new), True
        for _, inp, value in sets:
            node = [n for n in graph["graph"].values() if isinstance(n, dict) and n.get("nodeType") == types[inp]][0]
            ok = ok and node["inputs"].pop(inp, None) == value
        same = ok and graph == stock
    except Exception:
        same = False
    if not same:
        print(f"{name}{ext}: the edit did not come out as the stock graph plus the two values: not written")
        continue
    with open(dst, "wb") as f:
        f.write(new.encode("utf-8"))
    print(f'installed the pipeline template "{label(name)}" ({name}{ext}): {stock_name}{ext} with {types["maxIteration"]} maxIteration 2048 '
          f"and {types['localizerEstimatorMaxIterations']} localizerEstimatorMaxIterations 4096, Meshroom 2023.3's RANSAC counts")
PY
}

# upstream's new SfM pipeline, in the order it runs (paired below where Meshroom ships it)
NEWSFM_NODES="aliceVision_tracksBuilding aliceVision_relativePoseEstimating aliceVision_sfmBootstrapping aliceVision_sfmExpanding aliceVision_sfmTransform aliceVision_sfmColorizing aliceVision_intrinsicsTransforming aliceVision_exportImages"

if [ "${2:-}" = "--unpair" ]; then
  for name in aliceVision_depthMapEstimation aliceVision_featureMatching aliceVision_featureExtraction aliceVision_depthMapFiltering aliceVision_meshing aliceVision_texturing aliceVision_prepareDenseScene aliceVision_incrementalSfM aliceVision_imageMatching $NEWSFM_NODES; do
    if [ -x "$BIN/$name.cuda" ]; then mv -f "$BIN/$name.cuda" "$BIN/$name"; echo "restored $name"; else echo "$name: not paired"; fi
  done
  NODE="$MESHROOM/lib/meshroom/nodes/aliceVision/DepthMap.py"
  if [ -f "$NODE" ] && grep -q "Cheshire" "$NODE"; then rm -f "$NODE"; echo "removed the DepthMap node override (block of 48)"; fi
  NODE="$MESHROOM/aliceVision/share/meshroom/aliceVision/DepthMap.py"
  if [ -f "$NODE.meshroom" ] && grep -q "Cheshire" "$NODE"; then mv -f "$NODE.meshroom" "$NODE"; echo "restored Meshroom's DepthMap node"; fi
  fast_ransac_templates remove || echo "Fast Ransac templates: removal failed, see above"
  exit 0
fi
BUNDLE="${2:-$HOME/apps/cheshire/bundle}"
CHECK_ONLY=0
[ "${3:-}" = "--check" ] && CHECK_ONLY=1
[ -x "$BUNDLE/bin/aliceVision_depthMapEstimation" ] || { echo "no aliceVision_depthMapEstimation in $BUNDLE/bin"; exit 1; }
BUNDLE=$(cd "$BUNDLE" && pwd)
# A CUDA bundle carries its CUDA runtime (lib/libcudart.so.*), which an HIP bundle never does. Each
# wrapper records which this one is, so that auto runs the bundle when it matches the card.
if compgen -G "$BUNDLE/lib/libcudart.so*" >/dev/null; then
  BACKEND=cuda; AUTO_MESHROOM='! nvidia-smi >/dev/null 2>&1'
else
  BACKEND=hip; AUTO_MESHROOM='nvidia-smi >/dev/null 2>&1'
fi

# The options Meshroom's own binary takes must all be taken by the bundle's, except the one the
# wrapper drops (DepthMap's --sgmFilteringAxes): a Meshroom node passes options its node description
# knows, which are options Meshroom's binary takes, and a bundle older than that Meshroom would fail
# mid-job with "unrecognised option". Reads both --help texts, which needs no GPU. Returns 0 when
# compatible, or when it cannot tell (Meshroom's binary lists no options); 1 with the missing
# options printed. Options that kept their names but changed meaning are past what this can see.
compatible() {  # name  [option the wrapper drops]
  local name="$1" drop="${2:-}" own="$BIN/$1" mr ours missing required unknown
  [ -e "$BIN/$1.cuda" ] && own="$BIN/$1.cuda"   # once paired, Meshroom's own binary is <name>.cuda
  # lib64: Meshroom 2026.1's AliceVision keeps its libraries there, and its binaries' RUNPATH is a literal
  # "\$ORIGIN/../lib64" (escaped once too often), so they find nothing by themselves; without this every node
  # reported "listed no options" and went unchecked.
  mr=$(ALICEVISION_ROOT="$MESHROOM/aliceVision" LD_LIBRARY_PATH="$MESHROOM/aliceVision/lib:$MESHROOM/aliceVision/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$own" --help 2>&1 || true)
  ours=$(ALICEVISION_ROOT="$BUNDLE" LD_LIBRARY_PATH="$BUNDLE/lib" "$BUNDLE/bin/$1" --help 2>&1 || true)
  # The options the bundle's binary lists under its "Required parameters:" heading, up to the next heading, each at
  # the start of its line ("  --method arg", "  -i [ --input ] arg"). After 0.3.9: the bundle's sfmBootstrapping
  # (AliceVision develop) required --method, which Meshroom 2025.1's node never passes - its own binary has no such
  # option - and the paired node stopped at "is required but missing".
  required=$(awk '/^[^[:space:]].*:[[:space:]]*$/ { f = ($0 ~ /^Required parameters:/); next } f' <<<"$ours" \
             | grep -oE -- '^[[:space:]]+(-[[:alnum:]]+[[:space:]]+\[[[:space:]]+)?--[A-Za-z][A-Za-z0-9_.]*' \
             | grep -oE -- '--[A-Za-z][A-Za-z0-9_.]*$' | sed 's/^/ /' | LC_ALL=C sort -u || true)
  # --help is left out: no node passes it, and whether a build lists it differs (Meshroom 2023.3's
  # Windows binaries do, its Linux ones and the bundle's do not)
  mr=$(grep -o -- ' --[A-Za-z][A-Za-z0-9_.]*' <<<"$mr" | grep -vxF -- ' --help' | LC_ALL=C sort -u || true)
  ours=$(grep -o -- ' --[A-Za-z][A-Za-z0-9_.]*' <<<"$ours" | grep -vxF -- ' --help' | LC_ALL=C sort -u || true)
  if [ -z "$mr" ]; then echo "$1: Meshroom's binary listed no options, compatibility not checked"; return 0; fi
  missing=$(LC_ALL=C comm -23 <(printf '%s\n' "$mr") <(printf '%s\n' "$ours") | grep -vxF -- " $drop" | tr '\n' ' ' || true)
  if [ -n "${missing// /}" ]; then
    echo "$1: Meshroom's binary takes options this bundle's does not:$missing(a newer Meshroom than the bundle was built for?)"
    return 1
  fi
  # and an option the bundle's binary requires must be one Meshroom's knows, or Meshroom's node never passes it
  unknown=$(LC_ALL=C comm -23 <(printf '%s\n' "$required") <(printf '%s\n' "$mr") | grep -v '^$' | tr '\n' ' ' || true)
  if [ -n "${unknown// /}" ]; then
    echo "$1: this bundle's binary requires options Meshroom's does not know:$unknown(a bundle newer than this Meshroom?)"
    return 1
  fi
  [ "$CHECK_ONLY" = 1 ] && echo "$1: compatible ($(wc -l <<<"$mr") options)"
  return 0
}

# A node this run leaves to Meshroom - the option check refused it, or the bundle lacks it or predates its port -
# can still carry an earlier pairing's wrapper, which would go on exec'ing that pairing's bundle while the line
# before says Meshroom keeps its own (found after 0.3.9: re-pairing with an older bundle left the new pipeline's
# nodes on the newer one). Put Meshroom's binary back.
leave() {  # name
  local target="$BIN/$1"
  [ "$CHECK_ONLY" = 1 ] && return 0
  if [ -e "$target.cuda" ]; then
    mv -f "$target.cuda" "$target"
    echo "$1: an earlier pairing's wrapper removed, Meshroom's own binary back"
  fi
  return 0
}

pair() {  # name  drop-option
  local name="$1" drop="${2:-}" target="$BIN/$1"
  # a node this Meshroom does not have would otherwise get a wrapper with no binary of Meshroom's behind it
  # (and the mv below would stop the script under set -e)
  if [ ! -e "$target" ] && [ ! -e "$target.cuda" ]; then echo "$name: this Meshroom has no such binary, left alone"; return 0; fi
  if ! compatible "$name" "$drop"; then echo "$name: not paired, Meshroom keeps its own binary"; leave "$name"; return 0; fi
  [ "$CHECK_ONLY" = 1 ] && return 0
  if [ ! -e "$target.cuda" ]; then mv "$target" "$target.cuda"; fi
  cat > "$target" <<EOF
#!/bin/bash
# Cheshire pairing (scripts/linux/meshroom-pair.sh): $name on whichever GPU is in the box.
# The bundle is a $BACKEND build. auto (the default) runs it when it matches the card - a CUDA
# bundle when an NVIDIA card answers nvidia-smi, an HIP bundle when none does - and otherwise
# Meshroom's own binary, kept beside this file as .cuda. Decided per run, so swapping cards needs
# no re-pairing. CHESHIRE_BACKEND=auto|cheshire|meshroom forces one, for every paired node.
#
# Until 0.3.8 auto meant "Meshroom whenever an NVIDIA card is present": right while Cheshire was
# AMD-only, and a paired CUDA bundle then ran nothing unless asked for. CHESHIRE_DEPTHMAP=cuda|hip
# is the older spelling, from when "hip" and "the Cheshire bundle" were the same thing, and is
# still honoured.
#
# The bundle's env.sh is the persistent place for CHESHIRE_* settings (USING.md), but it was sourced
# only after this decision, so a CHESHIRE_BACKEND set there never took effect (docs/roadmap.md,
# 0.3.6 tooling debts). It is read first now, in a subshell that hands back only the two backend
# variables: the rest of env.sh (node-amd-setup.sh writes LD_LIBRARY_PATH=<bundle>/lib into it) must
# not reach Meshroom's own binary on the branch below. A value in the node's environment still wins.
if [ -z "\${CHESHIRE_BACKEND:-}\${CHESHIRE_DEPTHMAP:-}" ] && [ -f "$BUNDLE/../env.sh" ]; then
  CHESHIRE_ENV_BACKEND=\$( . "$BUNDLE/../env.sh" >/dev/null 2>&1; printf '%s %s' "\${CHESHIRE_BACKEND:--}" "\${CHESHIRE_DEPTHMAP:--}" )
  read -r CHESHIRE_BACKEND CHESHIRE_DEPTHMAP <<<"\$CHESHIRE_ENV_BACKEND"
  [ "\$CHESHIRE_BACKEND" = - ] && CHESHIRE_BACKEND=
  [ "\$CHESHIRE_DEPTHMAP" = - ] && CHESHIRE_DEPTHMAP=
fi
CHESHIRE_MODE="\${CHESHIRE_BACKEND:-}"
if [ -z "\$CHESHIRE_MODE" ]; then
  case "\${CHESHIRE_DEPTHMAP:-auto}" in
    cuda) CHESHIRE_MODE=meshroom ;;
    hip)  CHESHIRE_MODE=cheshire ;;
    *)    CHESHIRE_MODE="\${CHESHIRE_DEPTHMAP:-auto}" ;;
  esac
fi
if [ "\$CHESHIRE_MODE" = meshroom ] || { [ "\$CHESHIRE_MODE" = auto ] && $AUTO_MESHROOM; }; then
  echo "[cheshire] $name: Meshroom's own binary ($target.cuda)" >&2
  exec "$target.cuda" "\$@"
fi
# Meshroom's environment stays; the Cheshire bundle's libraries go first so the Cheshire build
# resolves its own OpenImageIO/Boost/ROCm sonames, not the Meshroom bundle's older ones.
export ALICEVISION_ROOT="$BUNDLE"
export LD_LIBRARY_PATH="$BUNDLE/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
# per-node knobs: CHESHIRE_BRIDGE_* for the memory bridge (docs/02-memory-bridge.md), CHESHIRE_GPU_MATCHER=0 for the CPU matcher
[ -f "$BUNDLE/../env.sh" ] && . "$BUNDLE/../env.sh"
ARGS=()
while [ \$# -gt 0 ]; do
  case "\$1" in
    ${drop:-__none__}) shift 2 ;;
    *) ARGS+=("\$1"); shift ;;
  esac
done
# Say which binary is about to run, the way the Windows launcher does. Without it a node's
# provenance can only be inferred from what its port prints, and that is not always decisive:
# Meshroom's own featureExtraction is a CUDA PopSIFT and prints the same "Choosing device 0" line
# as ours, so an unpaired node looked paired to the end-to-end gate.
echo "[cheshire] $name: Cheshire build ($BUNDLE/bin/$name)" >&2
exec "$BUNDLE/bin/$name" "\${ARGS[@]}"
EOF
  chmod +x "$target"
  echo "paired: $target -> $BUNDLE/bin/$name (Meshroom's binary kept as $target.cuda)"
}

pair aliceVision_depthMapEstimation --sgmFilteringAxes
# only a bundle with the GPU matcher understands Meshroom 2023.3's --rangeStart/--rangeSize; older
# bundles carry the plain CPU featureMatching, which must not be put in Meshroom's way
fm_help=$(ALICEVISION_ROOT="$BUNDLE" LD_LIBRARY_PATH="$BUNDLE/lib" "$BUNDLE/bin/aliceVision_featureMatching" --help 2>&1 || true)   # not piped: pipefail + grep -q would SIGPIPE the probe
if grep -q -- '--rangeStart' <<<"$fm_help"; then
  pair aliceVision_featureMatching
else
  echo "bundle's aliceVision_featureMatching has no GPU matcher (pre-v0.2.5): DepthMap paired only"
  leave aliceVision_featureMatching
fi

# GPU SIFT (docs/14): only pair featureExtraction when the bundle's binary actually links
# popsift, otherwise the node would move CPU SIFT from one build to another for nothing.
# Note the describer falls back to CPU silently when no GPU is visible to HIP, so a paired
# node that still logs [cpu] means the runtime cannot see the card, not that pairing failed.
# The executable does not link popsift directly - libaliceVision_feature.so does, and the
# executable picks it up transitively - so test that library. Not with ldd: the bundle sets
# RUNPATH $ORIGIN/../lib, and ldd without LD_LIBRARY_PATH reports its siblings as not found,
# which greps to nothing and would silently refuse to pair a perfectly good bundle.
# Match libpopsift.so*, not libpopsift.so. A bundle may carry only the versioned soname - the
# v0.3.0 Linux CUDA bundle ships libpopsift.so.0.10.0 with no unversioned symlink, while the HIP
# one has the plain name - and testing the plain name silently refused to pair GPU SIFT on a
# package that has it. It failed quietly twice over: the node then runs Meshroom's own binary,
# which on an NVIDIA box is also a CUDA PopSIFT and prints the same "Choosing device 0" line, so
# the end-to-end gate scored it a pass.
if [ -x "$BUNDLE/bin/aliceVision_featureExtraction" ] \
   && compgen -G "$BUNDLE/lib/libpopsift.so*" > /dev/null \
   && grep -aq libpopsift.so "$BUNDLE/lib/libaliceVision_feature.so" 2>/dev/null; then
  pair aliceVision_featureExtraction
else
  echo "bundle's aliceVision_featureExtraction has no GPU SIFT: not paired"
  leave aliceVision_featureExtraction
fi
# DepthMapFilter (v0.2.6+): the bundle's depthMapFiltering carries the GPU vote pass (its --help says so)
df_help=$(ALICEVISION_ROOT="$BUNDLE" LD_LIBRARY_PATH="$BUNDLE/lib" "$BUNDLE/bin/aliceVision_depthMapFiltering" --help 2>&1 || true)
if grep -q 'CHESHIRE_GPU_FILTER' <<<"$df_help"; then
  pair aliceVision_depthMapFiltering
else
  echo "bundle's aliceVision_depthMapFiltering has no GPU pass (pre-v0.2.6): not paired"
  leave aliceVision_depthMapFiltering
fi
# Meshing (v0.2.7+): the bundle's meshing carries the GPU graph-weight votes (its --help says so)
ms_help=$(ALICEVISION_ROOT="$BUNDLE" LD_LIBRARY_PATH="$BUNDLE/lib" "$BUNDLE/bin/aliceVision_meshing" --help 2>&1 || true)
if grep -q 'CHESHIRE_GPU_VOTE' <<<"$ms_help"; then
  pair aliceVision_meshing
else
  echo "bundle's aliceVision_meshing has no GPU votes (pre-v0.2.7): not paired"
  leave aliceVision_meshing
fi
# StructureFromMotion (v0.3.3+): the bundle's incrementalSfM finishes a resection pass with the bundle
# adjustment upstream skips - the "invalid map<K, T> key" crash of Meshroom #2344 on large sets (docs/04)
sf_help=$(ALICEVISION_ROOT="$BUNDLE" LD_LIBRARY_PATH="$BUNDLE/lib" "$BUNDLE/bin/aliceVision_incrementalSfM" --help 2>&1 || true)
if grep -q 'CHESHIRE_SFM_PENDING_BA' <<<"$sf_help"; then
  pair aliceVision_incrementalSfM
else
  echo "bundle's aliceVision_incrementalSfM is upstream's (pre-v0.3.3): not paired"
  leave aliceVision_incrementalSfM
fi
# ImageMatching (v0.3.5+): the bundle's imageMatching can pair views by GPS distance
# (CHESHIRE_GPS_PAIRING_RADIUS, off unless set; its --help says so)
im_help=$(ALICEVISION_ROOT="$BUNDLE" LD_LIBRARY_PATH="$BUNDLE/lib" "$BUNDLE/bin/aliceVision_imageMatching" --help 2>&1 || true)
if grep -q 'CHESHIRE_GPS_PAIRING' <<<"$im_help"; then
  pair aliceVision_imageMatching
else
  echo "bundle's aliceVision_imageMatching is upstream's (pre-v0.3.5): not paired"
  leave aliceVision_imageMatching
fi
# Texturing (v0.2.8+): the bundle's texturing carries the GPU pyramid + rasterisation (its --help says so)
tx_help=$(ALICEVISION_ROOT="$BUNDLE" LD_LIBRARY_PATH="$BUNDLE/lib" "$BUNDLE/bin/aliceVision_texturing" --help 2>&1 || true)
if grep -q 'CHESHIRE_GPU_TEX' <<<"$tx_help"; then
  pair aliceVision_texturing
else
  echo "bundle's aliceVision_texturing has no GPU pass (pre-v0.2.8): not paired"
  leave aliceVision_texturing
fi
# PrepareDenseScene (v0.2.9+): the bundle's prepareDenseScene runs its image loop on every core (its --help says so)
pd_help=$(ALICEVISION_ROOT="$BUNDLE" LD_LIBRARY_PATH="$BUNDLE/lib" "$BUNDLE/bin/aliceVision_prepareDenseScene" --help 2>&1 || true)
if grep -q 'CHESHIRE_PDS_THREADS' <<<"$pd_help"; then
  pair aliceVision_prepareDenseScene
else
  echo "bundle's aliceVision_prepareDenseScene is upstream's (pre-v0.2.9): not paired"
  leave aliceVision_prepareDenseScene
fi
# Upstream's new SfM pipeline (after 0.3.9): Meshroom 2025.1 runs it in Photogrammetry Experimental, upstream's
# nightly in Photogrammetry, on Meshroom's own binaries - SfMExpanding alone 334 s on 41 views where the bundle's
# takes about 30 (docs/04). Its nodes are paired only where Meshroom ships the pipeline, its own sfmExpanding being
# the sign: Meshroom 2023.3 carries three of these binaries and no template that runs them. Each node behind the
# option check, like the rest; a bundle without one leaves it to Meshroom.
if [ -e "$BIN/aliceVision_sfmExpanding" ] || [ -e "$BIN/aliceVision_sfmExpanding.cuda" ]; then
  for name in $NEWSFM_NODES; do
    if [ -x "$BUNDLE/bin/$name" ]; then pair "$name"; else echo "$name: the bundle does not carry it, Meshroom keeps its own"; leave "$name"; fi
  done
else
  echo "this Meshroom has no aliceVision_sfmExpanding (2023.3): upstream's new SfM pipeline is not there to pair"
fi
# The DepthMap node in blocks of 48 views instead of 12 (docs/04, 0.3.4 "the depth-map node was
# loading images"): each chunk is a process that loads the SfM data, probes the device and starts
# cold, 74 times at 884 views. Same attributes, same UID, caches stay valid. Meshroom 2023.3 compiled
# its nodes into lib/meshroom/nodes: the bundle's meshroom-overrides/DepthMap.py loads the compiled
# node and re-declares it with the larger block, and Python prefers the .py beside the .pyc, so
# copying it in is the whole install. Meshroom 2025.1 ships them as source in
# aliceVision/share/meshroom/aliceVision: its DepthMap.py is kept as DepthMap.py.meshroom, a name the
# node loader skips, and meshroom-overrides/DepthMap.2025.py, which loads that, takes its place.
NODES="$MESHROOM/lib/meshroom/nodes/aliceVision"
NODES25="$MESHROOM/aliceVision/share/meshroom/aliceVision"
OVR="$BUNDLE/share/cheshire/meshroom-overrides"
# the Fast Ransac templates (see fast_ransac_templates above)
[ "$CHECK_ONLY" = 1 ] || fast_ransac_templates install || echo "Fast Ransac templates: not written, see above"
if [ "$CHECK_ONLY" = 1 ]; then
  echo "--check: nothing changed"
elif [ ! -f "$OVR/DepthMap.py" ]; then
  echo "bundle carries no meshroom-overrides (pre-0.3.4): DepthMap keeps Meshroom's block of 12"
elif [ -f "$NODES/DepthMap.pyc" ]; then
  cp -f "$OVR/DepthMap.py" "$NODES/DepthMap.py" && echo "installed the DepthMap node override: blocks of 48 views (CHESHIRE_DEPTHMAP_BLOCK=0 for Meshroom's 12)"
elif [ ! -f "$NODES25/DepthMap.py" ]; then
  echo "no DepthMap node in $NODES or $NODES25: node override not installed"
elif [ ! -f "$OVR/DepthMap.2025.py" ]; then
  echo "bundle carries no Meshroom 2025 node override (pre-0.3.6): DepthMap keeps Meshroom's block of 12"
else
  # once only: a re-pair finds its own override in DepthMap.py and must not keep that as Meshroom's
  grep -q "Cheshire" "$NODES25/DepthMap.py" || mv -f "$NODES25/DepthMap.py" "$NODES25/DepthMap.py.meshroom"
  cp -f "$OVR/DepthMap.2025.py" "$NODES25/DepthMap.py" \
    && echo "installed the Meshroom 2025 DepthMap node override: blocks of 48 views (CHESHIRE_DEPTHMAP_BLOCK=0 for Meshroom's 12)"
fi
