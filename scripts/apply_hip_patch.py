#!/usr/bin/env python3
"""Apply Cheshire's HIP-backend changes to the AliceVision submodule working tree.

Idempotent: run it again after a submodule update and it re-applies (or reports
anchors that moved). Also regenerates patches/0002-hip-backend-cmake.patch from the
resulting `git diff` so the change set stays reviewable / upstreamable.

What it does
  * src/cmake/config.hpp.in           + ALICEVISION_HAVE_HIP()
  * src/CMakeLists.txt                + ALICEVISION_USE_HIP option, HIP detection after the
                                        CUDA block. A HIP build sets ALICEVISION_HAVE_CUDA=1
                                        (the CUDA sources are what gets compiled) and routes
                                        ALICEVISION_CUDA_LIBRARIES to hip::host.
  * src/aliceVision/depthMap/CMakeLists.txt
                                      + on HIP: device sources = one unity TU, host sources
                                        compiled as HIP, CUDA::cudart -> ${ALICEVISION_CUDA_LIBRARIES}
  * src/aliceVision/depthMap/cuda/hip/  new: compat shims + unity TU (copied from hip/compat, hip/port)
"""
from __future__ import annotations
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AV = ROOT / "third_party" / "aliceVision"
# CHESHIRE_AV_DIR: patch another AliceVision checkout instead (a worktree of an upstream PR, to see which anchors it moves)
if os.environ.get("CHESHIRE_AV_DIR"):
    AV = Path(os.environ["CHESHIRE_AV_DIR"]).resolve()
MARK = "# --- cheshire HIP backend ---"
NL = chr(10)
STEP7M = [('    // landmarks\n    for (auto& itLandmark : sfmData.getLandmarks())\n    {\n        const IndexT landmarkId = itLandmark.first;\n        const sfmData::Observations& observations = itLandmark.second.getObservations();\n\n        assert(observations.size() >= 2);\n\n        std::array<bool, 3> states = {false, false, false};\n        for (const auto& observationIt : observations)\n        {\n            const int distance = getViewDistance(observationIt.first);\n            const EEstimatorParameterState viewState = getStateFromDistance(distance);\n            states.at(static_cast<std::size_t>(viewState)) = true;\n        }\n\n        // in the general case, a landmark can NOT have observations from refined AND ignored cameras.\n        // in practice, there is a minimal number of common points to declare the connection between images.\n        // so we can have some points that are not declared in the graph of cameras connections.\n        // for these particular cases, we can have landmarks with refined AND ignored cameras.\n        // in this particular case, we prefer to ignore the landmark to avoid wrong/unconstraint refinements.\n\n        if (!states.at(static_cast<std::size_t>(EEstimatorParameterState::REFINED)) ||\n            states.at(static_cast<std::size_t>(EEstimatorParameterState::IGNORED)))\n        {\n            itLandmark.second.setState(EEstimatorParameterState::IGNORED);\n            _statePerLandmarkId[landmarkId] = EEstimatorParameterState::IGNORED;\n        }\n        else\n        {\n            itLandmark.second.setState(EEstimatorParameterState::REFINED);\n            _statePerLandmarkId[landmarkId] = EEstimatorParameterState::REFINED;\n        }\n    }\n}\n', "    // landmarks\n    // cheshire (step 7m, 0.3.7): each view's state once, the landmarks' states on every core, and the map refilled in\n    // id order with an end hint (the landmarks come sorted by id); the same states in the same map\n    std::unordered_map<IndexT, EEstimatorParameterState> cheshireViewState;\n    cheshireViewState.reserve(_distancePerViewId.size());\n    for (const auto& [viewId, distance] : _distancePerViewId)\n        cheshireViewState.emplace(viewId, getStateFromDistance(distance));\n    const EEstimatorParameterState cheshireOutside = getStateFromDistance(-1);   // getViewDistance of a view not in the graph\n\n    std::vector<sfmData::Landmarks::iterator> cheshireLandmarks;\n    cheshireLandmarks.reserve(sfmData.getLandmarks().size());\n    for (auto it = sfmData.getLandmarks().begin(); it != sfmData.getLandmarks().end(); ++it)\n        cheshireLandmarks.push_back(it);\n    std::vector<EEstimatorParameterState> cheshireStates(cheshireLandmarks.size());\n\n#pragma omp parallel for schedule(static, 4096)\n    for (std::ptrdiff_t li = 0; li < static_cast<std::ptrdiff_t>(cheshireLandmarks.size()); ++li)\n    {\n        auto& itLandmark = *cheshireLandmarks[static_cast<std::size_t>(li)];\n        const sfmData::Observations& observations = itLandmark.second.getObservations();\n\n        assert(observations.size() >= 2);\n\n        std::array<bool, 3> states = {false, false, false};\n        for (const auto& observationIt : observations)\n        {\n            const auto vs = cheshireViewState.find(observationIt.first);\n            const EEstimatorParameterState viewState = vs == cheshireViewState.end() ? cheshireOutside : vs->second;\n            states.at(static_cast<std::size_t>(viewState)) = true;\n        }\n\n        // in the general case, a landmark can NOT have observations from refined AND ignored cameras.\n        // in practice, there is a minimal number of common points to declare the connection between images.\n        // so we can have some points that are not declared in the graph of cameras connections.\n        // for these particular cases, we can have landmarks with refined AND ignored cameras.\n        // in this particular case, we prefer to ignore the landmark to avoid wrong/unconstraint refinements.\n\n        const EEstimatorParameterState state = (!states.at(static_cast<std::size_t>(EEstimatorParameterState::REFINED)) ||\n                                                states.at(static_cast<std::size_t>(EEstimatorParameterState::IGNORED)))\n                                                 ? EEstimatorParameterState::IGNORED\n                                                 : EEstimatorParameterState::REFINED;\n        itLandmark.second.setState(state);\n        cheshireStates[static_cast<std::size_t>(li)] = state;\n    }\n    for (std::size_t li = 0; li < cheshireLandmarks.size(); ++li)\n        _statePerLandmarkId.emplace_hint(_statePerLandmarkId.end(), cheshireLandmarks[li]->first, cheshireStates[li]);\n}\n")]
STEP7K = [('    std::set<IndexT>::iterator it;\n#pragma omp parallel private(it)\n    {\n        for (it = allTracksInNewViews.begin(); it != allTracksInNewViews.end(); ++it)\n        {\n#pragma omp single nowait\n            {\n                const std::size_t trackId = *it;\n\n                const track::Track& track = _map_tracks.at(trackId);\n\n                std::set<IndexT> allViewsSharingTheTrack;\n                std::transform(track.featPerView.begin(),\n                               track.featPerView.end(),\n                               std::inserter(allViewsSharingTheTrack, allViewsSharingTheTrack.begin()),\n                               stl::RetrieveKey());\n\n                std::set<IndexT> allReconstructedViewsSharingTheTrack;\n                std::set_intersection(allViewsSharingTheTrack.begin(),\n                                      allViewsSharingTheTrack.end(),\n                                      allReconstructedViews.begin(),\n                                      allReconstructedViews.end(),\n                                      std::inserter(allReconstructedViewsSharingTheTrack, allReconstructedViewsSharingTheTrack.begin()));\n\n                if (allReconstructedViewsSharingTheTrack.size() >= _params.minNbObservationsForTriangulation)\n                {\n#pragma omp critical\n                    mapTracksToTriangulate[trackId] = allReconstructedViewsSharingTheTrack;\n                }\n            }\n        }\n    }\n}\n', "    // cheshire (step 7k, 0.3.7): a slot per track in a parallel loop, then the map filled in track order; upstream\n    // handed the set's elements out one `omp single` at a time and inserted each under a critical section\n    const std::vector<IndexT> cheshireTracks(allTracksInNewViews.begin(), allTracksInNewViews.end());\n    std::vector<std::set<IndexT>> cheshireShared(cheshireTracks.size());\n#pragma omp parallel for schedule(dynamic, 256)\n    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(cheshireTracks.size()); ++k)\n    {\n        const std::size_t trackId = cheshireTracks[static_cast<std::size_t>(k)];\n\n        const track::Track& track = _map_tracks.at(trackId);\n\n        std::set<IndexT> allViewsSharingTheTrack;\n        std::transform(track.featPerView.begin(),\n                       track.featPerView.end(),\n                       std::inserter(allViewsSharingTheTrack, allViewsSharingTheTrack.begin()),\n                       stl::RetrieveKey());\n\n        std::set<IndexT>& allReconstructedViewsSharingTheTrack = cheshireShared[static_cast<std::size_t>(k)];\n        std::set_intersection(allViewsSharingTheTrack.begin(),\n                              allViewsSharingTheTrack.end(),\n                              allReconstructedViews.begin(),\n                              allReconstructedViews.end(),\n                              std::inserter(allReconstructedViewsSharingTheTrack, allReconstructedViewsSharingTheTrack.begin()));\n    }\n    for (std::size_t k = 0; k < cheshireTracks.size(); ++k)\n        if (cheshireShared[k].size() >= _params.minNbObservationsForTriangulation)\n            mapTracksToTriangulate[cheshireTracks[k]] = std::move(cheshireShared[k]);\n}\n"), ('struct ObservationData\n{\n    std::shared_ptr<camera::Pinhole> cam;\n    Pose3 pose;\n    Mat34 P;\n    Vec2 x;\n    Vec2 xUd;\n\n    bool isEmpty() const { return cam == nullptr; }\n};\n\nObservationData getObservationData(const SfMData& scene, feature::FeaturesPerView* featuresPerView, IndexT viewId, const track::Track& track)\n{\n    const View* view = scene.getViews().at(viewId).get();\n\n    std::shared_ptr<camera::IntrinsicBase> cam = scene.getIntrinsics().at(view->getIntrinsicId());\n    std::shared_ptr<camera::Pinhole> camPinHole = std::dynamic_pointer_cast<camera::Pinhole>(cam);\n\n    if (!camPinHole)\n    {\n        ALICEVISION_LOG_ERROR("Camera is not pinhole in triangulateMultiViewsLORANSAC");\n        return {nullptr, {}, {}, {}, {}};\n    }\n\n    Pose3 pose = scene.getPose(*view).getTransform();\n    Mat34 P = camPinHole->getProjectiveEquivalent(pose);\n\n    const auto& feature = featuresPerView->getFeatures(viewId, track.descType)[track.featPerView.at(viewId).featureId];\n    Vec2 x = feature.coords().cast<double>();\n    Vec2 xUd = cam->getUndistortedPixel(x);  // undistorted 2D point\n\n    return {camPinHole, pose, P, x, xUd};\n}\n', 'struct ObservationData\n{\n    camera::Pinhole* cam;   // cheshire (step 7k): a plain pointer, the scene holds the camera\n    Pose3 pose;\n    Mat34 P;\n    Vec2 x;\n    Vec2 xUd;\n\n    bool isEmpty() const { return cam == nullptr; }\n};\n\n// cheshire (step 7k, 0.3.7): a view\'s camera, pose and projection matrix, once per triangulation call (upstream\n// computed them per observation, copying the camera\'s shared_ptr each time)\nstruct CheshireViewData\n{\n    camera::Pinhole* cam = nullptr;\n    Pose3 pose;\n    Mat34 P;\n};\n\nCheshireViewData cheshireViewData(const SfMData& scene, IndexT viewId)\n{\n    CheshireViewData d;\n    const View* view = scene.getViews().at(viewId).get();\n\n    camera::IntrinsicBase* cam = scene.getIntrinsics().at(view->getIntrinsicId()).get();\n    camera::Pinhole* camPinHole = dynamic_cast<camera::Pinhole*>(cam);\n\n    if (!camPinHole)\n    {\n        ALICEVISION_LOG_ERROR("Camera is not pinhole in triangulateMultiViewsLORANSAC");\n        return d;\n    }\n\n    d.cam = camPinHole;\n    d.pose = scene.getPose(*view).getTransform();\n    d.P = camPinHole->getProjectiveEquivalent(d.pose);\n    return d;\n}\n\nObservationData getObservationData(const std::map<IndexT, CheshireViewData>& views,\n                                   feature::FeaturesPerView* featuresPerView,\n                                   IndexT viewId,\n                                   const track::Track& track)\n{\n    const CheshireViewData& v = views.at(viewId);\n    if (!v.cam)\n        return {nullptr, {}, {}, {}, {}};\n\n    const auto& feature = featuresPerView->getFeatures(viewId, track.descType)[track.featPerView.at(viewId).featureId];\n    Vec2 x = feature.coords().cast<double>();\n    Vec2 xUd = v.cam->getUndistortedPixel(x);  // undistorted 2D point\n\n    return {v.cam, v.pose, v.P, x, xUd};\n}\n'), ('    std::vector<IndexT> setTracksId;  // <trackId>\n    std::transform(mapTracksToTriangulate.begin(), mapTracksToTriangulate.end(), std::inserter(setTracksId, setTracksId.begin()), stl::RetrieveKey());\n\n#pragma omp parallel for\n    for (int i = 0; i < setTracksId.size(); i++)  // each track (already reconstructed or not)\n    {', "    std::vector<IndexT> setTracksId;  // <trackId>\n    std::transform(mapTracksToTriangulate.begin(), mapTracksToTriangulate.end(), std::inserter(setTracksId, setTracksId.begin()), stl::RetrieveKey());\n\n    // cheshire (step 7k, 0.3.7): each posed view's data once; each track's result in its own slot, applied below\n    std::map<IndexT, CheshireViewData> cheshireViews;\n    for (const std::set<IndexT>* views : {&previousReconstructedViews, &newReconstructedViews})\n        for (const IndexT viewId : *views)\n            if (!cheshireViews.count(viewId))\n                cheshireViews.emplace(viewId, cheshireViewData(scene, viewId));\n    std::vector<unsigned char> cheshireOutcome(setTracksId.size(), 0);   // 0 untouched, 1 landmark, 2 removed\n    std::vector<Landmark> cheshireLandmarks(setTracksId.size());\n\n#pragma omp parallel for\n    for (int i = 0; i < setTracksId.size(); i++)  // each track (already reconstructed or not)\n    {"), ('            const auto oi = getObservationData(scene, _featuresPerView, I, track);\n            const auto oj = getObservationData(scene, _featuresPerView, J, track);', '            const auto oi = getObservationData(cheshireViews, _featuresPerView, I, track);\n            const auto oj = getObservationData(cheshireViews, _featuresPerView, J, track);'), ('            if (angleBetweenRays(oi.pose, oi.cam.get(), oj.pose, oj.cam.get(), oi.x, oj.x) < _params.minAngleForTriangulation ||', '            if (angleBetweenRays(oi.pose, oi.cam, oj.pose, oj.cam, oi.x, oj.x) < _params.minAngleForTriangulation ||'), ('                    const auto o = getObservationData(scene, _featuresPerView, viewId, track);', '                    const auto o = getObservationData(cheshireViews, _featuresPerView, viewId, track);'), ('#pragma omp critical\n            {\n                scene.getLandmarks()[trackId] = landmark;\n            }\n        }\n        else\n        {\n#pragma omp critical\n            {\n                if (scene.getLandmarks().find(trackId) != scene.getLandmarks().end())\n                    scene.getLandmarks().erase(trackId);\n            }\n        }\n    }  // for all shared tracks\n}\n', '            cheshireLandmarks[i] = std::move(landmark);\n            cheshireOutcome[i] = 1;\n        }\n        else\n        {\n            cheshireOutcome[i] = 2;\n        }\n    }  // for all shared tracks\n\n    // cheshire (step 7k): the results into the scene, in track order (each track id once)\n    for (std::size_t i = 0; i < setTracksId.size(); ++i)\n    {\n        if (cheshireOutcome[i] == 1)\n            scene.getLandmarks()[setTracksId[i]] = std::move(cheshireLandmarks[i]);\n        else if (cheshireOutcome[i] == 2)\n            scene.getLandmarks().erase(setTracksId[i]);\n    }\n}\n')]
STEP7J_ENGINE = [('bool ReconstructionEngine_sequentialSfM::findConnectedViews(std::vector<ViewConnectionScore>& out_connectedViews,\n', "// cheshire (step 7j, 0.3.7): which track ids have a landmark (landmark ids are track ids), a byte per id, built\n// once per use in place of a std::set of all the landmarks' ids; a view's sorted track list is then filtered by it,\n// which gives exactly the ids std::set_intersection copied, in the same order\nstd::vector<char> cheshireLandmarkMask(const sfmData::Landmarks& landmarks)\n{\n    std::vector<char> mask(landmarks.empty() ? 0 : static_cast<std::size_t>(landmarks.rbegin()->first) + 1, 0);\n    for (const auto& landmark : landmarks)\n        mask[landmark.first] = 1;\n    return mask;\n}\n\nbool ReconstructionEngine_sequentialSfM::findConnectedViews(std::vector<ViewConnectionScore>& out_connectedViews,\n"), ('    // Collect tracksIds\n    std::set<size_t> reconstructed_trackId;\n    std::transform(_sfmData.getLandmarks().begin(),\n                   _sfmData.getLandmarks().end(),\n                   std::inserter(reconstructed_trackId, reconstructed_trackId.begin()),\n                   stl::RetrieveKey());\n\n    const std::set<IndexT> reconstructedIntrinsics', "    // Collect tracksIds\n    // cheshire (step 7j): a mask by track id, built once per call, not a std::set of every landmark's id\n    const std::vector<char> cheshireReconstructed = cheshireLandmarkMask(_sfmData.getLandmarks());\n\n    const std::set<IndexT> reconstructedIntrinsics"), ('        std::set_intersection(set_tracksIds.begin(),\n                              set_tracksIds.end(),\n                              reconstructed_trackId.begin(),\n                              reconstructed_trackId.end(),\n                              std::back_inserter(vec_trackIdForResection));', '        for (const std::size_t trackId : set_tracksIds)\n            if (trackId < cheshireReconstructed.size() && cheshireReconstructed[trackId] &&\n                (vec_trackIdForResection.empty() || vec_trackIdForResection.back() != trackId))\n                vec_trackIdForResection.push_back(trackId);'), ('    // A2. intersects the track list with the reconstructed\n    std::set<std::size_t> reconstructed_trackId;\n    std::transform(_sfmData.getLandmarks().begin(),\n                   _sfmData.getLandmarks().end(),\n                   std::inserter(reconstructed_trackId, reconstructed_trackId.begin()),\n                   stl::RetrieveKey());\n\n    // Get the ids of the already reconstructed tracks\n    std::set_intersection(set_tracksIds.begin(),\n                          set_tracksIds.end(),\n                          reconstructed_trackId.begin(),\n                          reconstructed_trackId.end(),\n                          std::inserter(resectionData.tracksId, resectionData.tracksId.begin()));', "    // A2. intersects the track list with the reconstructed\n    // cheshire (step 7j): a mask by track id, not a std::set of every landmark's id per view\n    const std::vector<char> cheshireReconstructed = cheshireLandmarkMask(_sfmData.getLandmarks());\n\n    // Get the ids of the already reconstructed tracks\n    for (const std::size_t trackId : set_tracksIds)\n        if (trackId < cheshireReconstructed.size() && cheshireReconstructed[trackId])\n            resectionData.tracksId.insert(resectionData.tracksId.end(), trackId);")]
STEP7J_GRAPH = [('    // get landmarks id. of all the reconstructed 3D points (: landmarks)\n    // TODO: avoid copy and use boost::transform_iterator\n    std::set<IndexT> landmarkIds;\n    std::transform(sfmData.getLandmarks().begin(), sfmData.getLandmarks().end(), std::inserter(landmarkIds, landmarkIds.begin()), stl::RetrieveKey());\n', "    // get landmarks id. of all the reconstructed 3D points (: landmarks)\n    // cheshire (step 7j, 0.3.7): which track ids have a landmark, a byte per id built once per call, in place of a\n    // std::set of all the landmarks' ids; each new view's sorted track list is filtered by it below, which gives\n    // exactly the ids std::set_intersection copied, in the same order\n    std::vector<char> landmarkIds(sfmData.getLandmarks().empty() ? 0 : static_cast<std::size_t>(sfmData.getLandmarks().rbegin()->first) + 1, 0);\n    for (const auto& landmark : sfmData.getLandmarks())\n        landmarkIds[landmark.first] = 1;\n"), ('        std::set_intersection(\n          newViewTrackIds.begin(), newViewTrackIds.end(), landmarkIds.begin(), landmarkIds.end(), std::back_inserter(newViewLandmarks));', '        for (const std::size_t trackId : newViewTrackIds)\n            if (trackId < landmarkIds.size() && landmarkIds[trackId] &&\n                (newViewLandmarks.empty() || newViewLandmarks.back() != static_cast<IndexT>(trackId)))\n                newViewLandmarks.push_back(static_cast<IndexT>(trackId));')]
STEP7I = [('#include <map>\n#include <random>\n', '#include <map>\n#include <random>\n#include <unordered_map>  // cheshire: step 7i\n'), ('    // assign each landmark to a view\n    for (ViewInfo& viewCardinal : sortedViewsCardinal)\n    {\n        std::vector<std::reference_wrapper<Landmark>> toKeep;\n        const IndexT viewId = viewCardinal.viewId;\n\n        for (int i = 0; i < remainingLandmarksToColor.size(); ++i)\n        {\n            Landmark& landmark = remainingLandmarksToColor.at(i);\n            auto it = landmark.getObservations().find(viewId);\n            if (it != landmark.getObservations().end())\n            {\n                viewCardinal.landmarks.push_back(landmark);\n            }\n            else\n            {\n                toKeep.push_back(landmark);\n            }\n        }\n        std::swap(toKeep, remainingLandmarksToColor);\n\n        if (remainingLandmarksToColor.empty())\n            break;\n    }\n', "    // assign each landmark to a view\n    // cheshire (step 7i, 0.3.7): each landmark goes to the first view of the order above that observes it. Upstream\n    // found it by one pass per view over the landmarks still unassigned (views x landmarks); here each view's rank in\n    // the order, then one pass over the landmarks, in their order: the same view for each, and each view's landmarks\n    // in the same order.\n    {\n        std::unordered_map<IndexT, std::size_t> cheshireRank;\n        cheshireRank.reserve(sortedViewsCardinal.size());\n        for (std::size_t r = 0; r < sortedViewsCardinal.size(); ++r)\n            cheshireRank.emplace(sortedViewsCardinal[r].viewId, r);\n        for (Landmark& landmark : remainingLandmarksToColor)\n        {\n            std::size_t best = sortedViewsCardinal.size();\n            for (const auto& observationPair : landmark.getObservations())\n            {\n                const auto it = cheshireRank.find(observationPair.first);\n                if (it != cheshireRank.end() && it->second < best)\n                    best = it->second;\n            }\n            if (best < sortedViewsCardinal.size())\n                sortedViewsCardinal[best].landmarks.push_back(landmark);\n        }\n    }\n")]
STEP7H_ENGINE = [('bool ReconstructionEngine_sequentialSfM::process()\n{\n    initializePyramidScoring();\n\n    if (fuseMatchesIntoTracks() == 0)\n    {\n', '// cheshire (step 7h, 0.3.7): CHESHIRE_SFM_PROFILE=1 - where the reconstruction\'s time goes, one line when it ends.\n// Each call site is timed where it does not nest in another; "other" is the rest.\nnamespace {\nstruct CheshireSfmPhases\n{\n    enum Phase\n    {\n        Pyramid, Tracks, InitialPairs, NextViews, Resect, Apply, ResectSerial, Triangulate, GraphUpdate, GraphDistances,\n        GraphStates, Adjust, Stats, PostAdjust, Register, Statistics, N\n    };\n    double t[N] = {};\n    long n[N] = {};\n};\nCheshireSfmPhases& cheshirePhases()\n{\n    static CheshireSfmPhases p;\n    return p;\n}\nvoid cheshireAddPhase(int k, std::chrono::steady_clock::time_point t0)\n{\n    cheshirePhases().t[k] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();\n    ++cheshirePhases().n[k];\n}\nstruct CheshirePhase\n{\n    int k;\n    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();\n    explicit CheshirePhase(int phase) : k(phase) {}\n    ~CheshirePhase() { cheshireAddPhase(k, t0); }\n};\nvoid cheshireLogPhases(double total)\n{\n    static const char* names[CheshireSfmPhases::N] = {"pyramid scoring", "tracks", "initial pairs", "next views", "resection",\n                                                      "apply", "resection (first use)", "triangulation", "graph update",\n                                                      "graph distances", "graph states", "adjust", "statistics per adjust",\n                                                      "post-adjust", "register", "statistics"};\n    const CheshireSfmPhases& P = cheshirePhases();\n    std::ostringstream os;\n    double known = 0.0;\n    for (int k = 0; k < CheshireSfmPhases::N; ++k)\n    {\n        os << (k ? ", " : "") << names[k] << " " << P.t[k] << " (" << P.n[k] << ")";\n        known += P.t[k];\n    }\n    ALICEVISION_LOG_INFO("cheshire: SfM profile: " << total << " s = " << os.str() << ", other " << total - known);\n}\n}  // namespace\n\nbool ReconstructionEngine_sequentialSfM::process()\n{\n    const auto cheshireProcessT0 = std::chrono::steady_clock::now();\n    {\n        CheshirePhase cheshireP(CheshireSfmPhases::Pyramid);\n        initializePyramidScoring();\n    }\n\n    std::size_t cheshireTracks = 0;\n    {\n        CheshirePhase cheshireP(CheshireSfmPhases::Tracks);\n        cheshireTracks = fuseMatchesIntoTracks();\n    }\n    if (cheshireTracks == 0)\n    {\n'), ('        std::vector<Pair> initialImagePairCandidates = getInitialImagePairsCandidates();\n', '        std::vector<Pair> initialImagePairCandidates;\n        {\n            CheshirePhase cheshireP(CheshireSfmPhases::InitialPairs);\n            initialImagePairCandidates = getInitialImagePairsCandidates();\n        }\n'), ('    exportStatistics(elapsedTime);\n\n    return !_sfmData.getPoses().empty();\n', '    {\n        CheshirePhase cheshireP(CheshireSfmPhases::Statistics);\n        exportStatistics(elapsedTime);\n    }\n    if (cheshire::sfmProfileEnabled())\n        cheshireLogPhases(std::chrono::duration<double>(std::chrono::steady_clock::now() - cheshireProcessT0).count());\n\n    return !_sfmData.getPoses().empty();\n'), ('        while (findNextBestViews(bestViewCandidates, viewsToVisit))\n', '        auto cheshireNextViews = [&] {\n            CheshirePhase cheshireP(CheshireSfmPhases::NextViews);\n            return findNextBestViews(bestViewCandidates, viewsToVisit);\n        };\n        while (cheshireNextViews())\n'), ('            registerChanges(linkedViewIds, newReconstructedViews);\n            std::set_union(\n              potentials.begin(), potentials.end(), linkedViewIds.begin(), linkedViewIds.end(), std::inserter(potentials, potentials.end()));\n', '            {\n                CheshirePhase cheshireP(CheshireSfmPhases::Register);\n                registerChanges(linkedViewIds, newReconstructedViews);\n                std::set_union(\n                  potentials.begin(), potentials.end(), linkedViewIds.begin(), linkedViewIds.end(), std::inserter(potentials, potentials.end()));\n            }\n'), ('#pragma omp parallel for\n    for (int k = 0; k < static_cast<int>(cheshireParallel.size()); ++k)\n        cheshireStatus[cheshireParallel[k]] = cheshireResect(cheshireParallel[k]);\n    for (int i : cheshireParallel)\n        cheshireApply(i);\n    for (int i : cheshireFirstUse)\n    {\n        cheshireStatus[i] = cheshireResect(i);\n        cheshireApply(i);\n    }\n', '    {\n        CheshirePhase cheshireP(CheshireSfmPhases::Resect);\n#pragma omp parallel for\n        for (int k = 0; k < static_cast<int>(cheshireParallel.size()); ++k)\n            cheshireStatus[cheshireParallel[k]] = cheshireResect(cheshireParallel[k]);\n    }\n    {\n        CheshirePhase cheshireP(CheshireSfmPhases::Apply);\n        for (int i : cheshireParallel)\n            cheshireApply(i);\n    }\n    {\n        CheshirePhase cheshireP(CheshireSfmPhases::ResectSerial);\n        for (int i : cheshireFirstUse)\n        {\n            cheshireStatus[i] = cheshireResect(i);\n            cheshireApply(i);\n        }\n    }\n'), ('    auto chrono_start = std::chrono::steady_clock::now();\n\n    // allow to use to the old triangulatation algorithm (using 2 views only)\n', '    auto chrono_start = std::chrono::steady_clock::now();\n    CheshirePhase cheshireP(CheshireSfmPhases::Triangulate);\n\n    // allow to use to the old triangulatation algorithm (using 2 views only)\n'), ('    if (_params.useLocalBundleAdjustment)\n        _localStrategyGraph->updateGraphWithNewViews(_sfmData, _map_tracksPerView, newReconstructedViews, _params.kMinNbOfMatches);\n', '    if (_params.useLocalBundleAdjustment)\n    {\n        CheshirePhase cheshireP(CheshireSfmPhases::GraphUpdate);\n        _localStrategyGraph->updateGraphWithNewViews(_sfmData, _map_tracksPerView, newReconstructedViews, _params.kMinNbOfMatches);\n    }\n'), ('        _localStrategyGraph->computeGraphDistances(_sfmData, newReconstructedViews);\n', '        {\n            CheshirePhase cheshireP(CheshireSfmPhases::GraphDistances);\n            _localStrategyGraph->computeGraphDistances(_sfmData, newReconstructedViews);\n        }\n'), ('        _localStrategyGraph->convertDistancesToStates(_sfmData);\n', '        {\n            CheshirePhase cheshireP(CheshireSfmPhases::GraphStates);\n            _localStrategyGraph->convertDistancesToStates(_sfmData);\n        }\n'), ('        _sfmData.resetParameterStates();\n', '        CheshirePhase cheshireP(CheshireSfmPhases::GraphStates);\n        _sfmData.resetParameterStates();\n'), ('            const bool success = BA.adjust(_sfmData, refineOptions);\n', '            bool success = false;\n            {\n                CheshirePhase cheshireP(CheshireSfmPhases::Adjust);\n                success = BA.adjust(_sfmData, refineOptions);\n            }\n'), ('            // save the current focal lengths values (for each intrinsic) in the history\n            if (_params.useLocalBundleAdjustment)\n                _localStrategyGraph->saveIntrinsicsToHistory(_sfmData);\n\n            // export and print information about the refinement\n            const BundleAdjustmentCeres::Statistics& statistics = BA.getStatistics();\n            statistics.exportToFile(_outputFolder, "bundle_adjustment.csv");\n            statistics.show();\n', '            CheshirePhase cheshireP(CheshireSfmPhases::Stats);\n            // save the current focal lengths values (for each intrinsic) in the history\n            if (_params.useLocalBundleAdjustment)\n                _localStrategyGraph->saveIntrinsicsToHistory(_sfmData);\n\n            // export and print information about the refinement\n            const BundleAdjustmentCeres::Statistics& statistics = BA.getStatistics();\n            statistics.exportToFile(_outputFolder, "bundle_adjustment.csv");\n            statistics.show();\n'), ('                                           &removedViewsIdIteration, cheshirePosesChecked);\n', '                                           &removedViewsIdIteration, cheshirePosesChecked);\n        cheshireAddPhase(CheshireSfmPhases::PostAdjust, cheshirePostT0);\n'), ('            _localStrategyGraph->removeViews(_sfmData, removedViewsIdIteration);\n', '            CheshirePhase cheshireP(CheshireSfmPhases::GraphUpdate);\n            _localStrategyGraph->removeViews(_sfmData, removedViewsIdIteration);\n')]
STEP7H_MAIN = [('#include <cstdlib>\n#include <filesystem>\n', '#include <chrono>   // cheshire: step 7h\n#include <sstream>\n#include <cstdlib>\n#include <filesystem>\n'), ('    // load input SfMData scene\n    sfmData::SfMData sfmData;\n    if (!sfmDataIO::load(sfmData, sfmDataFilename, sfmDataIO::ESfMData::ALL))\n    {\n        ALICEVISION_LOG_ERROR("The input SfMData file \'" + sfmDataFilename + "\' cannot be read.");\n        return EXIT_FAILURE;\n    }\n', '    // cheshire (step 7h, 0.3.7): CHESHIRE_SFM_PROFILE=1 - this program\'s phases, one line at the end\n    const bool cheshireProfile = ::cheshire::env::flag("CHESHIRE_SFM_PROFILE");\n    auto cheshireT = std::chrono::steady_clock::now();\n    const auto cheshireT0 = cheshireT;\n    std::ostringstream cheshireLine;\n    auto cheshireLap = [&](const char* what) {\n        const auto now = std::chrono::steady_clock::now();\n        cheshireLine << (cheshireLine.tellp() > 0 ? ", " : "") << what << " " << std::chrono::duration<double>(now - cheshireT).count();\n        cheshireT = now;\n    };\n\n    // load input SfMData scene\n    sfmData::SfMData sfmData;\n    if (!sfmDataIO::load(sfmData, sfmDataFilename, sfmDataIO::ESfMData::ALL))\n    {\n        ALICEVISION_LOG_ERROR("The input SfMData file \'" + sfmDataFilename + "\' cannot be read.");\n        return EXIT_FAILURE;\n    }\n    cheshireLap("scene");\n'), ('        ALICEVISION_LOG_ERROR("Invalid features.");\n        return EXIT_FAILURE;\n    }\n', '        ALICEVISION_LOG_ERROR("Invalid features.");\n        return EXIT_FAILURE;\n    }\n    cheshireLap("features");\n'), ('        ALICEVISION_LOG_ERROR("Unable to load matches.");\n        return EXIT_FAILURE;\n    }\n', '        ALICEVISION_LOG_ERROR("Unable to load matches.");\n        return EXIT_FAILURE;\n    }\n    cheshireLap("matches");\n'), ('    if (!sfmEngine.process())\n    {\n        ALICEVISION_LOG_ERROR("Failed to reconstruct.");\n        return EXIT_FAILURE;\n    }\n', '    cheshireLap("setup");\n    if (!sfmEngine.process())\n    {\n        ALICEVISION_LOG_ERROR("Failed to reconstruct.");\n        return EXIT_FAILURE;\n    }\n    cheshireLap("reconstruction");\n'), ('        sfm::applyTransform(sfmEngine.getSfMData(), 1.0, Eigen::Matrix3d::Identity(), t);\n    }\n', '        sfm::applyTransform(sfmEngine.getSfMData(), 1.0, Eigen::Matrix3d::Identity(), t);\n    }\n    cheshireLap("alignment");\n'), ('        sfmEngine.colorize();\n    }\n\n    sfmEngine.retrieveMarkersId();\n', '        sfmEngine.colorize();\n    }\n    cheshireLap("colours");\n\n    sfmEngine.retrieveMarkersId();\n    cheshireLap("markers");\n'), ('    sfm::generateSfMReport(sfmEngine.getSfMData(), (fs::path(extraInfoFolder) / "sfm_report.html").string());\n', '    sfm::generateSfMReport(sfmEngine.getSfMData(), (fs::path(extraInfoFolder) / "sfm_report.html").string());\n    cheshireLap("report");\n'), ('    ALICEVISION_LOG_INFO("Structure from Motion results:" << std::endl', '    cheshireLap("save");\n    if (cheshireProfile)\n        ALICEVISION_LOG_INFO("cheshire: SfM profile (main): "\n                             << std::chrono::duration<double>(std::chrono::steady_clock::now() - cheshireT0).count() << " s = "\n                             << cheshireLine.str());\n    ALICEVISION_LOG_INFO("Structure from Motion results:" << std::endl')]
STEP7G = [('#include <cstdlib>\n#include <filesystem>\n', '#include <cstdlib>\n#include <filesystem>\n\n#if defined(_WIN32)\n// cheshire (step 7g, 0.3.7): LLVM\'s OpenMP runtime (libomp140 on Windows)\nextern "C" void kmp_set_blocktime(int);\nextern "C" int kmp_get_blocktime(void);\n#endif\n'), ('int aliceVision_main(int argc, char** argv)\n{\n', 'int aliceVision_main(int argc, char** argv)\n{\n#if defined(_WIN32)\n    // cheshire (step 7g, 0.3.7): after a parallel region, LLVM\'s OpenMP runtime keeps its threads spinning for\n    // KMP_BLOCKTIME (200 ms); beside the single-threaded passes that follow one, that spinning cost the False\n    // Door\'s SfM about 5 % (and the bundle adjustment\'s factorisation half again, until 4d removed the pass\n    // before it). The threads sleep at once instead: KMP_BLOCKTIME in the environment, before the runtime\n    // starts, so every team takes it. Only the timing changes. CHESHIRE_OMP_BLOCKTIME=<ms> for another time;\n    // a KMP_BLOCKTIME of the user\'s own is left as it is.\n    const int cheshireBlocktime = static_cast<int>(::cheshire::env::integer("CHESHIRE_OMP_BLOCKTIME", 0));\n    const bool cheshireOwnBlocktime = std::getenv("KMP_BLOCKTIME") == nullptr;\n    if (cheshireOwnBlocktime)\n        _putenv_s("KMP_BLOCKTIME", std::to_string(cheshireBlocktime).c_str());\n#endif\n'), ('    // set maxThreads\n    HardwareContext hwc = cmdline.getHardwareContext();\n    omp_set_num_threads(hwc.getMaxThreads());\n', '    // set maxThreads\n    HardwareContext hwc = cmdline.getHardwareContext();\n    omp_set_num_threads(hwc.getMaxThreads());\n#if defined(_WIN32)\n    // cheshire (step 7g): the environment took unless the runtime had started before; then this thread\'s teams\n    if (cheshireOwnBlocktime)\n    {\n        const bool cheshireFromEnvironment = kmp_get_blocktime() == cheshireBlocktime;\n        if (!cheshireFromEnvironment)\n            kmp_set_blocktime(cheshireBlocktime);\n        ALICEVISION_LOG_INFO("cheshire: OpenMP threads wait " << kmp_get_blocktime() << " ms after a parallel region (CHESHIRE_OMP_BLOCKTIME"\n                             << (cheshireFromEnvironment ? ")" : "; the runtime had started: this thread\'s teams only)"));\n    }\n#endif\n')]
STEP7F_CMAKE = [('alicevision_add_library(aliceVision_sfm_bundle\n', '# cheshire (step 7f, 0.3.7): bundle adjustment\'s work per row and per landmark on the device (baDevice.cu); the\n# CUDA build rounds a*b+c twice, as the host and the HIP build do (step 5l)\nset(sfm_bundle_gpu_links "")\nif (ALICEVISION_HAVE_CUDA OR ALICEVISION_HAVE_HIP)\n    list(APPEND sfm_bundle_files_headers bundle/gpu/baDevice.hpp)\n    list(APPEND sfm_bundle_files_sources bundle/gpu/baDevice.cu)\n    if (ALICEVISION_HAVE_HIP)\n        set_source_files_properties(bundle/gpu/baDevice.cu PROPERTIES LANGUAGE HIP)\n    else()\n        set_source_files_properties(bundle/gpu/baDevice.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")\n    endif()\n    set(sfm_bundle_gpu_links ${ALICEVISION_CUDA_LIBRARIES})\nendif()\n\nalicevision_add_library(aliceVision_sfm_bundle\n'), ('        ${CERES_LIBRARIES}\n        LEMON::lemon\n)\n\nalicevision_add_library(aliceVision_sfm\n', '        ${CERES_LIBRARIES}\n        LEMON::lemon\n        ${sfm_bundle_gpu_links}\n)\nif (ALICEVISION_HAVE_CUDA OR ALICEVISION_HAVE_HIP)\n    target_compile_definitions(aliceVision_sfm_bundle PRIVATE ALICEVISION_HAVE_BA_DEVICE=1)  # cheshire: step 7f\nendif()\n\nalicevision_add_library(aliceVision_sfm\n')]
STEP7E_HPP = [('    void cheshirePersistCheck(const sfmData::SfMData& sfmData, const ceres::Problem& problem, bool preSync) const;\n', '    void cheshirePersistCheck(const sfmData::SfMData& sfmData, const ceres::Problem& problem, bool preSync) const;\n    // cheshire (step 7e, 0.3.7): the solve built from the SfM data directly (direct.inc)\n    bool cheshireDirectInScope(const sfmData::SfMData& sfmData, ERefineOptions refineOptions, std::string* why) const;\n    bool cheshireDirectAdjust(sfmData::SfMData& sfmData, ERefineOptions refineOptions, bool* ok);\n    void cheshireDirectCompare() const;\n    bool _cheshireDirectPending = false;\n    unsigned long long _cheshireDirectDigest = 0, _cheshireDirectDigestIn = 0;\n    int _cheshireDirectIterations = -1;\n    double _cheshireDirectFinalCost = 0.0;\n')]
STEP7E_CPP = [('    ALICEVISION_LOG_INFO("BundleAdjustmentCeres::adjust start");\n', '    ALICEVISION_LOG_INFO("BundleAdjustmentCeres::adjust start");\n    // cheshire (step 7e, 0.3.7): the solve built from the SfM data directly, without a ceres::Problem\n    // (direct.inc); anything it does not cover, and its check mode, carry on below as always\n    {\n        bool cheshireDirectOk = false;\n        if (cheshireDirectAdjust(sfmData, refineOptions, &cheshireDirectOk))\n            return cheshireDirectOk;\n    }\n'), ('    if (cheshirePersistAllowed(sfmData, refineOptions) && cheshirePersistentBuild(sfmData, refineOptions, landmarksBlockIds))\n', "    // (not while CHESHIRE_BA_DIRECT=check compares: the direct build is createProblem's program)\n    if (!_cheshireDirectPending && cheshirePersistAllowed(sfmData, refineOptions) && cheshirePersistentBuild(sfmData, refineOptions, landmarksBlockIds))\n"), ('        ceres::Solve(options, &problem, &summary);\n', '        ceres::Solve(options, &problem, &summary);\n    cheshireDirectCompare();  // cheshire (step 7e): CHESHIRE_BA_DIRECT=check\n'), ('#include "aliceVision/sfm/bundle/persistent.inc"  // cheshire: step 5r\n', '#include "aliceVision/sfm/bundle/persistent.inc"  // cheshire: step 5r\n#include "aliceVision/sfm/bundle/direct.inc"  // cheshire: step 7e\n')]
STEP7D = [('bool ReconstructionEngine_sequentialSfM::process()\n', '// cheshire (step 7d, 0.3.7): CHESHIRE_SFM_DIGEST=1, a digest of the scene at the stages of the loop, to find\n// where two runs part (with CHESHIRE_BA_DIGEST\'s digests of every solve)\nstatic void cheshireSceneDigest(const sfmData::SfMData& s, const char* where, long long id)\n{\n    static const bool on = ::cheshire::env::flag("CHESHIRE_SFM_DIGEST");\n    if (!on)\n        return;\n    auto mix = [](std::uint64_t h, const void* p, std::size_t n) {\n        const unsigned char* b = static_cast<const unsigned char*>(p);\n        for (std::size_t i = 0; i < n; ++i)\n            h = (h ^ b[i]) * 0x100000001b3ull;\n        return h;\n    };\n    std::uint64_t hi = 0xcbf29ce484222325ull, hp = hi, hl = hi, ho = hi;\n    for (const auto& it : s.getIntrinsics())\n    {\n        hi = mix(hi, &it.first, sizeof(it.first));\n        const std::vector<double> p = it.second->getParameters();\n        hi = mix(hi, p.data(), p.size() * sizeof(double));\n        if (auto isod = camera::IntrinsicScaleOffsetDisto::cast(it.second))\n        {\n            const std::vector<double> d = isod->getDistortionParams();\n            hi = mix(hi, d.data(), d.size() * sizeof(double));\n        }\n        const bool locked = it.second->isLocked();\n        hi = mix(hi, &locked, sizeof(locked));\n    }\n    for (const auto& it : s.getPoses())\n    {\n        hp = mix(hp, &it.first, sizeof(it.first));\n        const Mat3 R = it.second->getTransform().rotation();\n        const Vec3 c = it.second->getTransform().center();\n        hp = mix(hp, R.data(), 9 * sizeof(double));\n        hp = mix(hp, c.data(), 3 * sizeof(double));\n    }\n    for (const auto& it : s.getLandmarks())\n    {\n        hl = mix(hl, &it.first, sizeof(it.first));\n        hl = mix(hl, it.second.getX().data(), 3 * sizeof(double));\n        for (const auto& o : it.second.getObservations())\n        {\n            ho = mix(ho, &o.first, sizeof(o.first));\n            ho = mix(ho, o.second.getCoordinates().data(), 2 * sizeof(double));\n        }\n    }\n    ALICEVISION_LOG_INFO("cheshire: scene digest " << where << " " << id << ": intrinsics " << std::hex << hi << " poses " << hp << " landmarks " << hl\n                                                   << " observations " << ho << std::dec << " (" << s.getPoses().size() << " poses, "\n                                                   << s.getLandmarks().size() << " landmarks)");\n}\n\nbool ReconstructionEngine_sequentialSfM::process()\n'), ('            // Return the difference between reconstructed views and prevReconstructedViews\n            std::set<IndexT> newReconstructedViews = resection(_resectionId, bestViewCandidates, prevReconstructedViews);', '            cheshireSceneDigest(_sfmData, "batch", _resectionId);\n            // Return the difference between reconstructed views and prevReconstructedViews\n            std::set<IndexT> newReconstructedViews = resection(_resectionId, bestViewCandidates, prevReconstructedViews);\n            cheshireSceneDigest(_sfmData, "resected", _resectionId);'), ('            triangulate(prevReconstructedViews, newReconstructedViews);\n            bundleAdjustment(newReconstructedViews);\n\n            // Only update prevReconstructedViews after the resectioned views have been refined', '            triangulate(prevReconstructedViews, newReconstructedViews);\n            cheshireSceneDigest(_sfmData, "triangulated", _resectionId);\n            bundleAdjustment(newReconstructedViews);\n\n            // Only update prevReconstructedViews after the resectioned views have been refined'), ('            if (!success)\n                return false;  // not usable solution\n', '            if (!success)\n                return false;  // not usable solution\n            cheshireSceneDigest(_sfmData, "adjusted", _resectionId);\n'), ('        std::set<IndexT> removedViewsIdIteration;\n        cheshire::eraseUnstableAfterAdjust(', '        cheshireSceneDigest(_sfmData, "outliers", _resectionId);\n        std::set<IndexT> removedViewsIdIteration;\n        cheshire::eraseUnstableAfterAdjust('), ('        for (IndexT v : removedViewsIdIteration)\n            newReconstructedViews.erase(v);', '        cheshireSceneDigest(_sfmData, "unstable", _resectionId);\n        for (IndexT v : removedViewsIdIteration)\n            newReconstructedViews.erase(v);')]
STEP7C_LOOP_OLD = '    // add images to the 3D reconstruction\n#pragma omp parallel for\n    for (int i = 0; i < bestViewIds.size(); ++i)\n    {\n        const IndexT viewId = bestViewIds.at(i);\n        const View& view = *_sfmData.getViews().at(viewId);\n\n        if (view.isPartOfRig())\n        {\n            // some views can become indirectly localized when the sub-pose becomes defined\n            if (_sfmData.isPoseAndIntrinsicDefined(view.getViewId()))\n            {\n                ALICEVISION_LOG_DEBUG("Resection of image " << i << " was skipped." << std::endl\n                                                            << "View indirectly localized, sub-pose and pose already defined." << std::endl\n                                                            << "\\t- view id: " << viewId << std::endl\n                                                            << "\\t- rig id: " << view.getRigId() << std::endl\n                                                            << "\\t- sub-pose id: " << view.getSubPoseId());\n\n                continue;\n            }\n\n            // we cannot localize a view if it is part of an initialized rig with unknown rig pose and unknown sub-pose\n            const bool knownPose = _sfmData.existsPose(view);\n            const Rig& rig = _sfmData.getRig(view);\n            const RigSubPose& subpose = rig.getSubPose(view.getSubPoseId());\n\n            if (rig.isInitialized() && !knownPose && (subpose.status == ERigSubPoseStatus::UNINITIALIZED))\n            {\n                ALICEVISION_LOG_DEBUG("Resection of image " << i << " was skipped." << std::endl\n                                                            << "Rig initialized but unknown pose and sub-pose." << std::endl\n                                                            << "\\t- view id: " << viewId << std::endl\n                                                            << "\\t- rig id: " << view.getRigId() << std::endl\n                                                            << "\\t- sub-pose id: " << view.getSubPoseId());\n\n                continue;\n            }\n        }\n\n        ResectionData newResectionData;\n        newResectionData.error_max = _params.localizerEstimatorError;\n        newResectionData.max_iteration = _params.localizerEstimatorMaxIterations;\n        const bool hasResected = computeResection(viewId, newResectionData);\n\n#pragma omp critical\n        {\n            if (hasResected)\n            {\n                updateScene(viewId, newResectionData);\n                ALICEVISION_LOG_DEBUG("Resection of image " << i << " ( view id: " << viewId << " ) succeed.");\n                _sfmData.getViews().at(viewId)->setResectionId(resectionId);\n            }\n            else\n            {\n                ALICEVISION_LOG_DEBUG("Resection of image " << i << " ( view id: " << viewId << " ) was not possible.");\n            }\n        }\n    }\n\n'
STEP7C_LOOP_NEW = '    // add images to the 3D reconstruction\n    // cheshire (step 7c, 0.3.7): resection without races. Upstream resects the views in parallel and\n    // applies each result at once (updateScene, in an omp critical section) while the other threads read\n    // the same scene: the poses map one of them is inserting into (getValidViews,\n    // getReconstructedIntrinsics), the landmarks\' observations, and a new camera\'s intrinsics, which\n    // refinePose writes back on their first use while the others clone them. Here the views whose camera\n    // is already reconstructed are resected in parallel against the scene as it was and applied\n    // afterwards in view order; a view whose camera is not yet goes after them, one at a time, as upstream\n    // means it (the first refines the intrinsics, the next ones use them).\n    const std::set<IndexT> cheshireKnownIntrinsics = _sfmData.getReconstructedIntrinsics();\n    std::vector<int> cheshireParallel, cheshireFirstUse;\n    for (int i = 0; i < static_cast<int>(bestViewIds.size()); ++i)\n        (cheshireKnownIntrinsics.count(_sfmData.getViews().at(bestViewIds.at(i))->getIntrinsicId()) ? cheshireParallel : cheshireFirstUse)\n          .push_back(i);\n    std::vector<ResectionData> cheshireResections(bestViewIds.size());\n    std::vector<int> cheshireStatus(bestViewIds.size(), -1);  // -1 skipped, 0 not possible, 1 resected\n    auto cheshireResect = [&](int i) -> int {\n        const IndexT viewId = bestViewIds.at(i);\n        const View& view = *_sfmData.getViews().at(viewId);\n\n        if (view.isPartOfRig())\n        {\n            // some views can become indirectly localized when the sub-pose becomes defined\n            if (_sfmData.isPoseAndIntrinsicDefined(view.getViewId()))\n            {\n                ALICEVISION_LOG_DEBUG("Resection of image " << i << " was skipped." << std::endl\n                                                            << "View indirectly localized, sub-pose and pose already defined." << std::endl\n                                                            << "\\t- view id: " << viewId << std::endl\n                                                            << "\\t- rig id: " << view.getRigId() << std::endl\n                                                            << "\\t- sub-pose id: " << view.getSubPoseId());\n\n                return -1;\n            }\n\n            // we cannot localize a view if it is part of an initialized rig with unknown rig pose and unknown sub-pose\n            const bool knownPose = _sfmData.existsPose(view);\n            const Rig& rig = _sfmData.getRig(view);\n            const RigSubPose& subpose = rig.getSubPose(view.getSubPoseId());\n\n            if (rig.isInitialized() && !knownPose && (subpose.status == ERigSubPoseStatus::UNINITIALIZED))\n            {\n                ALICEVISION_LOG_DEBUG("Resection of image " << i << " was skipped." << std::endl\n                                                            << "Rig initialized but unknown pose and sub-pose." << std::endl\n                                                            << "\\t- view id: " << viewId << std::endl\n                                                            << "\\t- rig id: " << view.getRigId() << std::endl\n                                                            << "\\t- sub-pose id: " << view.getSubPoseId());\n\n                return -1;\n            }\n        }\n\n        ResectionData& newResectionData = cheshireResections[i];\n        newResectionData.error_max = _params.localizerEstimatorError;\n        newResectionData.max_iteration = _params.localizerEstimatorMaxIterations;\n        return computeResection(viewId, newResectionData) ? 1 : 0;\n    };\n    auto cheshireApply = [&](int i) {\n        const IndexT viewId = bestViewIds.at(i);\n        if (cheshireStatus[i] == 1)\n        {\n            updateScene(viewId, cheshireResections[i]);\n            ALICEVISION_LOG_DEBUG("Resection of image " << i << " ( view id: " << viewId << " ) succeed.");\n            _sfmData.getViews().at(viewId)->setResectionId(resectionId);\n        }\n        else if (cheshireStatus[i] == 0)\n        {\n            ALICEVISION_LOG_DEBUG("Resection of image " << i << " ( view id: " << viewId << " ) was not possible.");\n        }\n    };\n#pragma omp parallel for\n    for (int k = 0; k < static_cast<int>(cheshireParallel.size()); ++k)\n        cheshireStatus[cheshireParallel[k]] = cheshireResect(cheshireParallel[k]);\n    for (int i : cheshireParallel)\n        cheshireApply(i);\n    for (int i : cheshireFirstUse)\n    {\n        cheshireStatus[i] = cheshireResect(i);\n        cheshireApply(i);\n    }\n\n'
STEP7C_HTML_OLD = '                                                        _params.localizerEstimator);\n\n    if (!_htmlLogFile.empty())\n'
STEP7C_HTML_NEW = '                                                        _params.localizerEstimator);\n\n    // cheshire (step 7c): the report is one stream, and this runs on the parallel resections\n#pragma omp critical(cheshireResectionHtml)\n    if (!_htmlLogFile.empty())\n'
STEP7B = "    // cheshire (step 7b, 0.3.7): Cheshire's own solver where it covers the problem (the default;\n    // CHESHIRE_BA_SOLVER=ceres for Ceres; not in shadow mode, where Ceres drives); anything else stays with Ceres\n    if (cheshireShadowOn || !cheshire::own::solveInstead(problem, options, int(_ceresOptions.nbThreads),\n                                                          [this] { PrepareForEvaluation(true, true); }, &summary))\n        ceres::Solve(options, &problem, &summary);\n"
# step 7a's hook blocks (the BA solver's shadow mode), inserted around ceres::Solve
STEP7A_PRE = '    // cheshire (step 7a, 0.3.7): shadow mode. Cheshire\'s own solver runs in place on the problem\'s\n    // parameter blocks first, its result is kept, the starting values are put back, and Ceres then solves\n    // what it always did; one line compares the two (docs/notes/ba-own-solver.md).\n    const bool cheshireShadowOn = cheshire::own::shadowEnabled() && options.linear_solver_ordering &&\n                                  (options.linear_solver_type == ceres::DENSE_SCHUR || options.linear_solver_type == ceres::SPARSE_SCHUR);\n    cheshire::own::Result cheshireShadow;\n    cheshire::own::Recorder cheshireRecorder;\n    std::vector<double*> cheshireShadowBlocks;\n    std::vector<std::vector<double>> cheshireShadowFinal;\n    if (cheshireShadowOn)\n    {\n        problem.GetParameterBlocks(&cheshireShadowBlocks);\n        std::vector<std::vector<double>> saved(cheshireShadowBlocks.size());\n        for (size_t i = 0; i < cheshireShadowBlocks.size(); ++i)\n            saved[i].assign(cheshireShadowBlocks[i], cheshireShadowBlocks[i] + problem.ParameterBlockSize(cheshireShadowBlocks[i]));\n        cheshire::own::Options o;\n        o.sparse = options.linear_solver_type == ceres::SPARSE_SCHUR;\n        o.maxIterations = options.max_num_iterations;\n        o.maxConsecutiveInvalidSteps = options.max_num_consecutive_invalid_steps;\n        o.functionTolerance = options.function_tolerance;\n        o.gradientTolerance = options.gradient_tolerance;\n        o.parameterTolerance = options.parameter_tolerance;\n        o.initialRadius = options.initial_trust_region_radius;\n        o.maxRadius = options.max_trust_region_radius;\n        o.minRadius = options.min_trust_region_radius;\n        o.minRelativeDecrease = options.min_relative_decrease;\n        o.minDiagonal = options.min_lm_diagonal;\n        o.maxDiagonal = options.max_lm_diagonal;\n        o.jacobiScaling = options.jacobi_scaling;\n        o.threads = options.num_threads;\n        if (::cheshire::env::integer("CHESHIRE_BA_SHADOW", 0) == 3)\n        {\n            // the control: Ceres itself on one thread as the shadow, against Ceres on its usual threads\n            ceres::Solver::Options o1 = options;\n            o1.num_threads = 1;\n            o1.callbacks.clear();\n            cheshire::own::Recorder rec;\n            o1.callbacks.push_back(&rec);\n            ceres::Solver::Summary s1;\n            const auto c0 = std::chrono::steady_clock::now();\n            ceres::Solve(o1, &problem, &s1);\n            cheshireShadow.ok = true;\n            cheshireShadow.iterations = rec.iterations;\n            cheshireShadow.initialCost = s1.initial_cost;\n            cheshireShadow.finalCost = s1.final_cost;\n            cheshireShadow.termination = std::string("Ceres 1 thread: ") + ceres::TerminationTypeToString(s1.termination_type);\n            cheshireShadow.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();\n        }\n        else\n        {\n            const cheshire::own::ProblemSource cheshireSource(problem, *options.linear_solver_ordering);\n            cheshire::own::Solver cheshireSolver(cheshireSource, o, [this] { PrepareForEvaluation(true, true); });\n            cheshireShadow = cheshireSolver.solve();\n        }\n        cheshireShadowFinal.resize(cheshireShadowBlocks.size());\n        for (size_t i = 0; i < cheshireShadowBlocks.size(); ++i)\n        {\n            cheshireShadowFinal[i].assign(cheshireShadowBlocks[i], cheshireShadowBlocks[i] + saved[i].size());\n            std::copy(saved[i].begin(), saved[i].end(), cheshireShadowBlocks[i]);\n        }\n        PrepareForEvaluation(true, true);\n        options.callbacks.push_back(&cheshireRecorder);\n    }\n\n'
STEP7A_POST = '    if (cheshireShadowOn)\n    {\n        double maxAbs = 0.0, maxRel = 0.0;\n        for (size_t i = 0; i < cheshireShadowBlocks.size(); ++i)\n            for (size_t k = 0; k < cheshireShadowFinal[i].size(); ++k)\n            {\n                const double a = cheshireShadowBlocks[i][k], b = cheshireShadowFinal[i][k];\n                maxAbs = std::max(maxAbs, std::abs(a - b));\n                maxRel = std::max(maxRel, cheshire::own::relDiff(a, b));\n            }\n        ALICEVISION_LOG_INFO("cheshire: BA shadow (" << ceres::LinearSolverTypeToString(options.linear_solver_type) << "): "\n                             << cheshire::own::compare(cheshireShadow, cheshireRecorder.iterations, summary, maxAbs, maxRel, cheshireSolveS));\n        if (cheshire::own::shadowVerbose() && cheshireShadow.ok &&\n            (cheshireShadow.iterations.size() != cheshireRecorder.iterations.size() ||\n             cheshire::own::relDiff(cheshireShadow.finalCost, summary.final_cost) > 1e-9))\n            ALICEVISION_LOG_INFO("cheshire: BA shadow traces:" << cheshire::own::traces(cheshireShadow, cheshireRecorder.iterations));\n        // =4, the reverse: Cheshire\'s result is kept, so its trajectory drives and Ceres is the shadow\n        if (::cheshire::env::integer("CHESHIRE_BA_SHADOW", 0) == 4 && cheshireShadow.ok && cheshireShadow.termination.rfind("FAILURE", 0) != 0)\n        {\n            for (size_t i = 0; i < cheshireShadowBlocks.size(); ++i)\n                std::copy(cheshireShadowFinal[i].begin(), cheshireShadowFinal[i].end(), cheshireShadowBlocks[i]);\n            PrepareForEvaluation(true, true);\n            summary.final_cost = cheshireShadow.finalCost;\n        }\n    }\n'


# 8a (0.3.8): the .feat parse (applied in main(), before 6q).
STEP8A = [
    ("#include <iostream>\n#include <iterator>\n#include <fstream>\n#include <string>\n#include <vector>\n",
     "#include <charconv>  // cheshire: step 8a\n#include <iostream>\n#include <iterator>\n#include <fstream>\n"
     "#include <string>\n#include <system_error>\n#include <type_traits>\n#include <vector>\n"),
    (r"""/// Read feats from file
template<typename FeaturesT>
inline void loadFeatsFromFile(const std::string& sfileNameFeats, FeaturesT& vec_feat)
{
    vec_feat.clear();

    std::ifstream fileIn(sfileNameFeats);
""", r"""// cheshire (step 8a, 0.3.8): a PointFeature file is read in one go and parsed with std::from_chars. Upstream's
// istream_iterator over operator>> took 42.5 s for the 884-view False Door's 20 M features on 12 threads on Windows,
// and 30.8 s on one - MSVC's stream extraction serialises on its locale - where this takes 0.8 s. The same floats
// to the bit: both round correctly, and every feature of the False Door was compared under MSVC and libstdc++. It
// stops where the stream stops - at the end of the file, or at the first token the stream would not take, "nan"
// and "inf" included - and keeps only whole features. CHESHIRE_FEAT_READ=0 restores upstream's read.
namespace cheshire_feat {
inline bool space(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\v' || c == '\f'; }

inline void parse(const char* p, const char* e, std::vector<PointFeature>& out)
{
    out.reserve(static_cast<std::size_t>(e - p) / 32);
    for (;;)
    {
        float v[4];
        int k = 0;
        for (; k < 4; ++k)
        {
            while (p < e && space(*p))
                ++p;
            if (p < e && *p == '+')  // the stream takes a leading '+', from_chars does not
            {
                ++p;
                if (p < e && *p == '-')
                    break;
            }
            if (p == e)
                break;
            const char c = (*p == '-' && p + 1 < e) ? p[1] : *p;
            if (!((c >= '0' && c <= '9') || c == '.'))
                break;
            const auto r = std::from_chars(p, e, v[k]);
            if (r.ec != std::errc())
                break;
            p = r.ptr;
        }
        if (k < 4)
            return;
        out.emplace_back(v[0], v[1], v[2], v[3]);
    }
}
}  // namespace cheshire_feat

/// Read feats from file
template<typename FeaturesT>
inline void loadFeatsFromFile(const std::string& sfileNameFeats, FeaturesT& vec_feat)
{
    vec_feat.clear();

    if constexpr (std::is_same_v<FeaturesT, std::vector<PointFeature>>)
    {
        if (::cheshire::env::flag("CHESHIRE_FEAT_READ", true))
        {
            std::ifstream in(sfileNameFeats, std::ios::binary);
            if (!in.is_open())
                throw std::runtime_error("Can't load features file, can't open '" + sfileNameFeats + "' !");
            in.seekg(0, std::ios::end);
            const std::streamoff n = in.tellg();
            in.seekg(0, std::ios::beg);
            std::string buf(n > 0 ? static_cast<std::size_t>(n) : 0, '\0');
            if (n > 0 && !in.read(&buf[0], n))
                throw std::runtime_error("Can't load features file, '" + sfileNameFeats + "' is incorrect !");
            cheshire_feat::parse(buf.data(), buf.data() + buf.size(), vec_feat);
            return;
        }
    }

    std::ifstream fileIn(sfileNameFeats);
"""),
]

# 8b (0.3.8): 8-bit RGB read as 8-bit RGB, in 6n's direct read (applied in main(), after 6n, before 6q).
STEP8B = [
    ("    std::atomic<bool> announced{false};\n    ~CheshireReadDirectStats()",
     "    std::atomic<bool> announced{false}, announced8{false};  // announced8: step 8b\n    ~CheshireReadDirectStats()"),
    (r"""template<typename T>
bool cheshireReadDirect(const std::string& path, oiio::TypeDesc format, int nchannels, Image<T>& image, const ImageReadOptions& imageReadOptions)
{
    if (format != oiio::TypeDesc::FLOAT || (nchannels != 3 && nchannels != 4) || sizeof(T) != static_cast<std::size_t>(nchannels) * sizeof(float))
        return false;
""", r"""// cheshire (step 8b, 0.3.8): does OpenImageIO's uint8 -> float -> uint8 - upstream's way from an 8-bit file to an 8-bit
// image: a float ImageBuf read, then get_pixels as UINT8 - give every value back? Checked once per process, through
// the same calls, for all 256 values; the 8-bit direct read below is used only if it does.
bool cheshireUint8RoundTrip()
{
    static const bool same = [] {
        oiio::ImageBuf buf(oiio::ImageSpec(256, 1, 1, oiio::TypeDesc::FLOAT));
        if (!buf.set_pixels(buf.roi(), oiio::TypeDesc::FLOAT, cheshireUint8ToFloat()))
            return false;
        std::array<unsigned char, 256> back{};
        if (!buf.get_pixels(buf.roi(), oiio::TypeDesc::UINT8, back.data()))
            return false;
        for (int v = 0; v < 256; ++v)
            if (back[v] != v)
                return false;
        return true;
    }();
    return same;
}

template<typename T>
bool cheshireReadDirect(const std::string& path, oiio::TypeDesc format, int nchannels, Image<T>& image, const ImageReadOptions& imageReadOptions)
{
    // step 8b: an 8-bit RGB file read as 8-bit RGB (Image<RGBColor>: the SfM's colours, among others) with no colour
    // conversion in upstream's path, which reads it into a float ImageBuf and hands the pixels back as 8 bits - the
    // same bytes when the round trip above is the identity. Here the decoder's bytes are copied out: the decode and
    // none of the 144 MB float buffer of a 12 MP photo.
    const bool rgb8 = format == oiio::TypeDesc::UINT8 && nchannels == 3 && sizeof(T) == 3;
    if (!rgb8 && (format != oiio::TypeDesc::FLOAT || (nchannels != 3 && nchannels != 4) || sizeof(T) != static_cast<std::size_t>(nchannels) * sizeof(float)))
        return false;
"""),
    ("    // the 8-bit pixels: from the device decoder (step 6r) when it takes the file, else from OpenImageIO\n",
     "    if (rgb8 && (processor || !cheshireUint8RoundTrip()))\n"
     "        return false;  // step 8b: upstream converts the colour, or its conversions would not give the bytes back\n\n"
     "    // the 8-bit pixels: from the device decoder (step 6r) when it takes the file, else from OpenImageIO\n"),
    ("    const float* toFloat = cheshireUint8ToFloat();\n    image.resize(width, height, false);\n",
     r"""    if (rgb8)  // step 8b: the bytes, row by row
    {
        image.resize(width, height, false);
        unsigned char* dst8 = reinterpret_cast<unsigned char*>(image.data());
        for (int y = 0; y < height; ++y)
        {
            const unsigned char* s = src + y * ystride;
            unsigned char* d = dst8 + static_cast<std::size_t>(y) * width * 3;
            if (xstride == 3)
                std::memcpy(d, s, static_cast<std::size_t>(width) * 3);
            else
                for (int x = 0; x < width; ++x, s += xstride, d += 3)
                {
                    d[0] = s[0];
                    d[1] = s[1];
                    d[2] = s[2];
                }
        }
        ++cheshireReadDirectStats.direct;
        if (!cheshireReadDirectStats.announced8.exchange(true))
            ALICEVISION_LOG_INFO("cheshire: 8-bit images read as 8-bit RGB directly where no colour is converted, OpenImageIO's round trip "
                                 "through float being the identity (CHESHIRE_READ_DIRECT=0 to disable, CHESHIRE_READ_DIRECT_CHECK=1 to compare)");
        return true;
    }
    const float* toFloat = cheshireUint8ToFloat();
    image.resize(width, height, false);
"""),
    ("    const std::size_t n = static_cast<std::size_t>(direct.width()) * direct.height() * sizeof(T) / sizeof(float);\n",
     r"""    if constexpr (sizeof(T) % sizeof(float) != 0)  // step 8b: 8-bit pixels, compared byte for byte
    {
        const std::size_t px = static_cast<std::size_t>(direct.width()) * direct.height();
        std::size_t diff8 = 0, first8 = px;
        for (std::size_t i = 0; i < px; ++i)
            if (std::memcmp(direct.data() + i, upstream.data() + i, sizeof(T)) != 0)
            {
                if (!diff8)
                    first8 = i;
                ++diff8;
            }
        if (!diff8)
            ++cheshireReadDirectStats.identical;
        else
            ALICEVISION_LOG_WARNING("cheshire: direct 8-bit read check: " << path << ": " << diff8 << " of " << px << " pixels differ, first at " << first8);
        return;
    }
    const std::size_t n = static_cast<std::size_t>(direct.width()) * direct.height() * sizeof(T) / sizeof(float);
"""),
]


# 8c (0.3.8): the tracks' build without a set of every match end, and the tracks' pyramid on every core.
STEP8C_BUILDER = [
    (r"""    typedef std::set<IndexedFeaturePair> SetIndexedPair;

    // set of all features of all images: (imageIndex, featureIndex)
    SetIndexedPair allFeatures;

    // for each couple of images make the union according the pair matches
    for (const auto& matchesPerDescIt : pairwiseMatches)
    {
        const std::size_t& I = matchesPerDescIt.first.first;
        const std::size_t& J = matchesPerDescIt.first.second;
        const matching::MatchesPerDescType& matchesPerDesc = matchesPerDescIt.second;

        for (const auto& matchesIt : matchesPerDesc)
        {
            const feature::EImageDescriberType descType = matchesIt.first;
            const matching::IndMatches& matches = matchesIt.second;
            // we have correspondences between I and J image index.
            for (const matching::IndMatch& m : matches)
            {
                IndexedFeaturePair pairI(I, KeypointId(descType, m._i));
                IndexedFeaturePair pairJ(J, KeypointId(descType, m._j));
                allFeatures.insert(pairI);
                allFeatures.insert(pairJ);
            }
        }
    }

    // build the node indirection for each referenced feature
    MapIndexToNode map_indexToNode;
    map_indexToNode.reserve(allFeatures.size());
    _d->map_nodeToIndex.reserve(allFeatures.size());

    for (const IndexedFeaturePair& featPair : allFeatures)
    {
        lemon::ListDigraph::Node node = _d->graph.addNode();
        map_indexToNode.insert(std::make_pair(featPair, node));
        _d->map_nodeToIndex.insert(std::make_pair(node, featPair));
    }
""", r"""    // cheshire (step 8c, 0.3.8): the features of the matches marked per (view, describer), then one node each in
    // (view, describer, feature) order - the order the std::set<IndexedFeaturePair> upstream filled iterated in, so the
    // same nodes get the same ids - and each node found by index in the union below instead of by a binary search per
    // match end. Upstream inserted both ends of every match into the set: tens of millions of tree nodes on 884 views.
    std::map<std::pair<std::size_t, feature::EImageDescriberType>, std::vector<int>> cheshireNodes;  // per feature: node id + 1, 0 = in no match
    for (const auto& matchesPerDescIt : pairwiseMatches)
    {
        const std::size_t I = matchesPerDescIt.first.first;
        const std::size_t J = matchesPerDescIt.first.second;
        for (const auto& matchesIt : matchesPerDescIt.second)
        {
            std::vector<int>& markI = cheshireNodes[std::make_pair(I, matchesIt.first)];
            std::vector<int>& markJ = cheshireNodes[std::make_pair(J, matchesIt.first)];
            for (const matching::IndMatch& m : matchesIt.second)
            {
                if (m._i >= markI.size())
                    markI.resize(std::max<std::size_t>(std::size_t(m._i) + 1, markI.size() * 2), 0);
                markI[m._i] = 1;
                if (m._j >= markJ.size())
                    markJ.resize(std::max<std::size_t>(std::size_t(m._j) + 1, markJ.size() * 2), 0);
                markJ[m._j] = 1;
            }
        }
    }

    // build the node indirection for each referenced feature
    std::size_t cheshireCount = 0;
    for (const auto& vd : cheshireNodes)
        cheshireCount += static_cast<std::size_t>(std::count(vd.second.begin(), vd.second.end(), 1));
    _d->map_nodeToIndex.reserve(cheshireCount);
    for (auto& vd : cheshireNodes)
    {
        std::vector<int>& nodes = vd.second;
        for (std::size_t f = 0; f < nodes.size(); ++f)
        {
            if (!nodes[f])
                continue;
            lemon::ListDigraph::Node node = _d->graph.addNode();
            _d->map_nodeToIndex.insert(_d->map_nodeToIndex.end(), std::make_pair(node, IndexedFeaturePair(vd.first.first, KeypointId(vd.first.second, f))));
            nodes[f] = _d->graph.id(node) + 1;
        }
    }
"""),
    (r"""            for (const matching::IndMatch& m : matches)
            {
                IndexedFeaturePair pairI(I, KeypointId(descType, m._i));
                IndexedFeaturePair pairJ(J, KeypointId(descType, m._j));
                _d->tracksUF->join(map_indexToNode[pairI], map_indexToNode[pairJ]);
            }
""", r"""            // cheshire (step 8c): the nodes by index
            const std::vector<int>& nodesI = cheshireNodes.at(std::make_pair(I, descType));
            const std::vector<int>& nodesJ = cheshireNodes.at(std::make_pair(J, descType));
            for (const matching::IndMatch& m : matches)
            {
                _d->tracksUF->join(_d->graph.nodeFromId(nodesI[m._i] - 1), _d->graph.nodeFromId(nodesJ[m._j] - 1));
            }
"""),
]
STEP8C_PYRAMID = [
    (r"""    for (const auto& viewTracks : tracksPerView)
    {
        const auto viewId = viewTracks.first;
        auto& tracksPyramidIndex = tracksPyramidPerView[viewId];
        const View& view = *views.at(viewId).get();
""", r"""    // cheshire (step 8c, 0.3.8): the views on every core; each view's index is its own and is filled in the same order
#pragma omp parallel for schedule(dynamic)
    for (std::ptrdiff_t cheshireV = 0; cheshireV < static_cast<std::ptrdiff_t>(tracksPerView.size()); ++cheshireV)
    {
        const auto& viewTracks = *(tracksPerView.begin() + cheshireV);
        const auto viewId = viewTracks.first;
        auto& tracksPyramidIndex = tracksPyramidPerView.find(viewId)->second;
        const View& view = *views.at(viewId).get();
"""),
]


# 8d (0.3.8): AC-RANSAC skips the residual sort and bestNFA's scan for a model a histogram shows cannot beat minNFA.
STEP8D_ACR = [
    ("    return bestIndex;\n}\n\n/**\n * @brief An implementation of the \"Random Sample Consensus\"",
     r"""    return bestIndex;
}

// cheshire (step 8d, 0.3.8): a model changes nothing unless bestNFA puts it below minNFA, and almost none gets there
// (0.036 % of geometric filtering's models on 41 views at Meshroom 2025.1's 50,000 iterations), yet every one paid for
// the residual sort and bestNFA's scan: half of AC-RANSAC's time. A histogram of the unsorted residuals, a quarter binade
// per bucket, gives every rank k a residual it cannot be below (its bucket's lower edge), so an nfa it cannot be below:
// loge0 + (logalpha0 + dim log10(sqrt(edge) + FLT_EPSILON)) (k - s) + logc_n[k] + logc_k[k] rises with the residual
// (dim > 0, k > s). Over one bucket's ranks it is concave in k - log10 C(n,k) and log10 C(k,s) are, and the float tables
// are within `gap` of them - so the bucket's first and last rank bound it. When every bucket's bound is at least minNFA
// plus a margin for the rounding on both sides, bestNFA could not have returned a better model and the sort and the scan
// are skipped: 99.7 % of the models there, the bound costing a twentieth of what it replaces. Anything else - no model yet
// (minNFA infinite), a negative or NaN residual, a kernel with dim <= 0 - sorts and scans as before.
// CHESHIRE_ACR_BOUND=0 sorts every model; CHESHIRE_ACR_BOUND_CHECK=1 also sorts and scans every skipped model and
// counts those bestNFA would have taken.
inline bool cheshireAcrBoundCheck()
{
    static const bool on = ::cheshire::env::flag("CHESHIRE_ACR_BOUND_CHECK");
    return on;
}

struct CheshireAcrBoundStats
{
    std::atomic<long long> models{0}, skipped{0}, wrong{0};
    std::atomic<bool> announced{false};
};

inline CheshireAcrBoundStats& cheshireAcrBoundStats()
{
    static CheshireAcrBoundStats s;
    return s;
}

/// Buckets of the squared residual: a quarter binade each over [2^-54, 2^36), one below (lower edge 0) and one from 2^36
/// up. A key's bucket comes from its top 14 bits (sign, exponent and two mantissa bits).
struct CheshireAcrBuckets
{
    static constexpr int shift = 50;
    static constexpr std::int64_t u0 = std::int64_t(1023 - 54) * 4;  // key >> shift of 2^-54
    static constexpr std::int64_t u1 = std::int64_t(1023 + 36) * 4;  // key >> shift of 2^36
    static constexpr int count = int(u1 - u0) + 2;
    /// below log10(sqrt(e) + FLT_EPSILON) for every e in the bucket: its value at the lower edge, less 1e-12
    double g[count];
    CheshireAcrBuckets()
    {
        for (int b = 0; b < count; ++b)
        {
            const double edge = b == 0 ? 0.0 : std::bit_cast<double>(std::uint64_t(u0 + b - 1) << shift);
            g[b] = std::log10(std::sqrt(edge) + double(std::numeric_limits<float>::epsilon())) - 1e-12;
        }
    }
};

/// What the bound needs of one ACRANSAC call: logc_n[k] + logc_k[k] per k, and the slack its comparisons carry
struct CheshireAcrBoundSetup
{
    std::vector<double> c;
    double slack = 0.0;
    bool usable = false;
};

inline CheshireAcrBoundSetup cheshireAcrBoundSetup(std::size_t s,
                                                   double logalpha0,
                                                   double loge0,
                                                   double dim,
                                                   const std::vector<float>& logc_n,
                                                   const std::vector<float>& logc_k)
{
    CheshireAcrBoundSetup r;
    static const bool on = ::cheshire::env::flag("CHESHIRE_ACR_BOUND", true);
    if (!on || !(dim > 0.0 && std::isfinite(dim) && std::isfinite(logalpha0) && std::isfinite(loge0)) || logc_n.size() < 2 ||
        logc_n.size() != logc_k.size())
        return r;
    const std::size_t n = logc_n.size() - 1;
    r.c.resize(n + 1);
    // gap: how far the tables are from log10 C(n,k) + log10 C(k,s), which the sums below track within 1e-6 + 1e-15 n^2
    double cn = 0.0, ck = 0.0, maxc = 0.0, gap = 0.0;
    for (std::size_t k = 0; k <= n; ++k)
    {
        r.c[k] = double(logc_n[k]) + double(logc_k[k]);
        maxc = std::max(maxc, std::abs(r.c[k]));
        if (k == 0)
            continue;
        cn += std::log10(double(n - k + 1) / double(k));
        if (k > s)
        {
            ck += std::log10(double(k) / double(k - s));
            gap = std::max(gap, std::abs(r.c[k] - (cn + ck)));
        }
    }
    if (!std::isfinite(maxc) || !std::isfinite(gap))
        return r;
    // the margin: the rounding of bestNFA's expression and of the bound's, each a few ulps of terms below
    // |loge0| + |logc| + n (|logalpha0| + 7 dim), and the library's log10 within an ulp - covered a million times over
    const double margin = 1e-6 + 1e-9 * (std::abs(loge0) + maxc + double(n) * (std::abs(logalpha0) + 8.0 * dim + 1.0));
    r.slack = margin + 2.0 * (gap + 1e-6 + 1e-15 * double(n) * double(n));
    r.usable = true;
    CheshireAcrBoundStats& st = cheshireAcrBoundStats();
    if (!st.announced.load(std::memory_order_relaxed) && !st.announced.exchange(true))
        ALICEVISION_LOG_INFO("cheshire: AC-RANSAC skips the residual sort and the NFA scan of models that cannot beat the best so far "
                             "(CHESHIRE_ACR_BOUND=0 to sort every model, CHESHIRE_ACR_BOUND_CHECK=1 to check every skip)");
    return r;
}

/// True when bestNFA cannot find an nfa below minNFA among these residuals (as kernel.errors left them, unsorted)
inline bool cheshireAcrCannotBeat(const CheshireAcrBoundSetup& setup,
                                  const std::vector<double>& residuals,
                                  std::size_t s,
                                  double logalpha0,
                                  double loge0,
                                  double maxThreshold,
                                  double dim,
                                  double minNFA)
{
    using B = CheshireAcrBuckets;
    static const B buckets;
    if (!setup.usable || !(minNFA < std::numeric_limits<double>::infinity()) || !(maxThreshold >= 0.0) ||
        residuals.size() + 1 != setup.c.size())
        return false;
    const std::size_t n = residuals.size();
    std::uint32_t hist[B::count] = {};
    const std::uint64_t tkey = std::bit_cast<std::uint64_t>(maxThreshold);
    bool odd = false;
    std::size_t last = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        const std::uint64_t key = std::bit_cast<std::uint64_t>(residuals[i]);
        odd |= key > 0x7FF0000000000000ull;  // negative, -0.0 or NaN
        last += key <= tkey;                 // not above maxThreshold
        std::int64_t b = std::int64_t(key >> B::shift) - B::u0 + 1;
        b = b < 0 ? 0 : (b > B::count - 1 ? B::count - 1 : b);
        ++hist[b];
    }
    if (odd)
        return false;
    // bestNFA evaluates k = s+1 .. last (it stops at the first residual above maxThreshold); in sorted order the ranks of
    // bucket b follow those of bucket b-1
    const double limit = minNFA + setup.slack;
    std::size_t r = 0;
    for (int b = 0; b < B::count && r < last; ++b)
    {
        const std::uint32_t cnt = hist[b];
        if (!cnt)
            continue;
        const std::size_t lo = std::max(r + 1, s + 1), hi = std::min(r + cnt, last);
        r += cnt;
        if (lo > hi)
            continue;
        const double a = logalpha0 + dim * buckets.g[b];
        if (loge0 + a * double(lo - s) + setup.c[lo] < limit || loge0 + a * double(hi - s) + setup.c[hi] < limit)
            return false;
    }
    return true;
}

/// CHESHIRE_ACR_BOUND_CHECK=1, on a skipped model: bestNFA's answer for it must not be below minNFA
inline void cheshireAcrBoundCompare(const ErrorIndex& full, double minNFA)
{
    ++cheshireAcrBoundStats().skipped;
    if (full.first < minNFA)
    {
        ++cheshireAcrBoundStats().wrong;
        ALICEVISION_LOG_WARNING("cheshire: AC-RANSAC bound check: a skipped model has nfa " << full.first << " at " << full.second
                                                                                            << ", below minNFA " << minNFA);
    }
}

/// cheshire (step 8d): what CHESHIRE_ACR_BOUND_CHECK=1 found, once the caller's estimations are done
inline void cheshireAcrBoundReport()
{
    const CheshireAcrBoundStats& s = cheshireAcrBoundStats();
    if (s.models.load())
        ALICEVISION_LOG_INFO("cheshire: AC-RANSAC bound check: " << s.skipped.load() << " of " << s.models.load()
                                                                 << " models skipped the sort and the NFA scan, " << s.wrong.load()
                                                                 << " of them below minNFA in bestNFA");
}

""" + "/**\n * @brief An implementation of the \"Random Sample Consensus\""),
    ("    makelogcombi(sizeSample, nData, vec_logc_k, vec_logc_n);\n",
     r"""    makelogcombi(sizeSample, nData, vec_logc_k, vec_logc_n);
    // cheshire (step 8d): what the bound on each model's NFA needs of this call
    const CheshireAcrBoundSetup cheshireBound =
      cheshireAcrBoundSetup(sizeSample, kernel.logalpha0(), loge0, kernel.errorVectorDimension(), vec_logc_n, vec_logc_k);
"""),
    ("                    for (size_t i = 0; i < nData; ++i)\n"
     "                        vec_keys[i] = std::bit_cast<std::uint64_t>(vec_residuals_[i]);\n"
     "                    cheshireRadixSortResiduals(vec_keys, vec_keysScratch);\n"
     "                    // Most meaningful discrimination inliers/outliers\n"
     "                    best = bestNFA(sizeSample, kernel.logalpha0(), vec_keys, loge0, maxThreshold, vec_logc_n, vec_logc_k, kernel.errorVectorDimension());\n",
     r"""                    // cheshire (step 8d): most models cannot beat minNFA, which the unsorted residuals show
                    const bool cheshireSkip = cheshireAcrCannotBeat(cheshireBound, vec_residuals_, sizeSample, kernel.logalpha0(), loge0,
                                                                    maxThreshold, kernel.errorVectorDimension(), minNFA);
                    if (cheshireAcrBoundCheck())
                        ++cheshireAcrBoundStats().models;
                    if (!cheshireSkip || cheshireAcrBoundCheck())
                    {
                        for (size_t i = 0; i < nData; ++i)
                            vec_keys[i] = std::bit_cast<std::uint64_t>(vec_residuals_[i]);
                        cheshireRadixSortResiduals(vec_keys, vec_keysScratch);
                        // Most meaningful discrimination inliers/outliers
                        best = bestNFA(sizeSample, kernel.logalpha0(), vec_keys, loge0, maxThreshold, vec_logc_n, vec_logc_k, kernel.errorVectorDimension());
                        if (cheshireSkip)
                            cheshireAcrBoundCompare(best, minNFA);
                    }
                    if (cheshireSkip)
                        best = ErrorIndex(std::numeric_limits<double>::infinity(), sizeSample);  // not below minNFA
"""),
]
STEP8D_GF = [
    ("#include <aliceVision/config.hpp>\n", "#include <aliceVision/config.hpp>\n#include <aliceVision/robustEstimation/ACRansac.hpp>  // cheshire: step 8d\n"),
    ("        ++progressDisplay;\n    }\n}\n", "        ++progressDisplay;\n    }\n    robustEstimation::cheshireAcrBoundReport();  // cheshire (step 8d): CHESHIRE_ACR_BOUND_CHECK's count\n}\n"),
]

# 8e (0.3.8): the epipolar residuals of a model in one vectorised loop, with Eigen's arithmetic.
STEP8E_FE = [
    ("#include <aliceVision/multiview/relativePose/ISolverErrorRelativePose.hpp>\n",
     "#include <aliceVision/multiview/relativePose/ISolverErrorRelativePose.hpp>\n"
     "#include <aliceVision/system/Logger.hpp>  // cheshire: step 8e\n"
     "#include <atomic>  // cheshire\n#include <bit>  // cheshire\n#include <cmath>  // cheshire\n"
     "#include <cstdint>  // cheshire\n#include <vector>  // cheshire\n"),
    ("        return Square(F_x.dot(y)) / F_x.head<2>().squaredNorm();\n    }\n};\n\nstruct EpipolarSphericalDistanceError\n",
     r"""        return Square(F_x.dot(y)) / F_x.head<2>().squaredNorm();
    }
};

/**
 * cheshire (step 8e, 0.3.8): FundamentalEpipolarDistanceError::error for every correspondence of one model, in a loop
 * the compiler vectorises, with Eigen's arithmetic operation for operation. The kernels' errors() called error() once
 * per correspondence - two Vec3 from the columns, F x, the dot product and the norm - at 5.7 ns a residual inside
 * geometric filtering. Eigen evaluates F x for aligned fixed sizes as rows 0 and 1 in one packet (F(.,0) a0, then
 * F(.,1) a1 added - a fused multiply-add where Eigen vectorises with FMA - then F(.,2) times 1) and row 2 unvectorised
 * as c0 + (c1 + c2); the dot product with y adds its first two products as a packet, then the third term; the squared
 * norm is F x's first two squares added. Below, each rounding is its own statement, so the compiler fuses nothing
 * Eigen does not. Checked bit for bit against error() on 12 M residuals with clang-cl /arch:AVX2 and /arch:AVX and
 * GCC 15 -march=core2 (this build's Windows and Linux flags); cheshireEpipolarFast() checks it again on first use.
 */
inline void cheshireEpipolarDistanceErrors(const Mat3& F, const Mat& x1, const Mat& x2, std::vector<double>& out)
{
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    const double f00 = F(0, 0), f10 = F(1, 0), f20 = F(2, 0), f01 = F(0, 1), f11 = F(1, 1), f21 = F(2, 1), f02 = F(0, 2),
                 f12 = F(1, 2), f22 = F(2, 2);
    const std::size_t n = x1.cols();
    out.resize(n);
    const double* __restrict a = x1.data();
    const double* __restrict b = x2.data();
    double* __restrict e = out.data();
    for (std::size_t i = 0; i < n; ++i)
    {
        const double a0 = a[2 * i], a1 = a[2 * i + 1], b0 = b[2 * i], b1 = b[2 * i + 1];
#ifdef EIGEN_VECTORIZE_FMA
        const double u0 = std::fma(a1, f01, f00 * a0);
        const double u1 = std::fma(a1, f11, f10 * a0);
#else
        const double m00 = f00 * a0, m10 = f10 * a0;
        const double m01 = f01 * a1, m11 = f11 * a1;
        const double u0 = m00 + m01;
        const double u1 = m10 + m11;
#endif
        const double fx0 = u0 + f02;
        const double fx1 = u1 + f12;
        const double m21 = f21 * a1;
        const double m20 = f20 * a0;
        const double s2 = m21 + f22;
        const double fx2 = m20 + s2;
        const double p0 = fx0 * b0;
        const double p1 = fx1 * b1;
        const double s = p0 + p1;
        const double d = s + fx2;
        const double q0 = fx0 * fx0;
        const double q1 = fx1 * fx1;
        const double nn = q0 + q1;
        const double dd = d * d;
        e[i] = dd / nn;
    }
}

/// cheshire (step 8e): cheshireEpipolarDistanceErrors against error(), bit for bit, on fixed pseudo-random inputs
inline bool cheshireEpipolarSelfTest()
{
    std::uint64_t state = 0x9E3779B97F4A7C15ull;
    auto next = [&state] {  // in [-1, 1)
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return double(std::int64_t(state >> 11) - (std::int64_t(1) << 52)) * 0x1p-52;
    };
    constexpr int n = 61;  // odd, so a vector loop's remainder runs too
    Mat x1(2, n), x2(2, n);
    for (int i = 0; i < n; ++i)
    {
        x1(0, i) = next();
        x1(1, i) = next();
        x2(0, i) = next();
        x2(1, i) = next();
    }
    FundamentalEpipolarDistanceError est;
    std::vector<double> fast;
    for (int m = 0; m < 32; ++m)
    {
        Mat3 F;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                F(r, c) = next() * (m % 4 == 3 ? 1e-7 : m % 4 == 2 ? 1e5 : 1.0);
        const robustEstimation::Mat3Model model(F);
        cheshireEpipolarDistanceErrors(F, x1, x2, fast);
        for (int i = 0; i < n; ++i)
            if (std::bit_cast<std::uint64_t>(fast[i]) != std::bit_cast<std::uint64_t>(est.error(model, x1.col(i), x2.col(i))))
                return false;
    }
    return true;
}

/// cheshire (step 8e): whether the kernels use cheshireEpipolarDistanceErrors. CHESHIRE_ACR_RESIDUALS=0 turns it off,
/// and so does a failed self-test (another Eigen, other flags).
inline bool cheshireEpipolarFast()
{
    static const bool on = [] {
        if (!::cheshire::env::flag("CHESHIRE_ACR_RESIDUALS", true))
            return false;
        if (cheshireEpipolarSelfTest())
            return true;
        ALICEVISION_LOG_WARNING("cheshire: the vectorised epipolar distance does not reproduce FundamentalEpipolarDistanceError "
                                "with this build's Eigen and flags, so the per-point loop is used");
        return false;
    }();
    return on;
}

inline bool cheshireEpipolarCheck()
{
    static const bool on = ::cheshire::env::flag("CHESHIRE_ACR_RESIDUALS_CHECK");
    return on;
}

struct CheshireEpipolarStats
{
    std::atomic<long long> residuals{0}, differ{0};
};

inline CheshireEpipolarStats& cheshireEpipolarStats()
{
    static CheshireEpipolarStats s;
    return s;
}

/// cheshire (step 8e): what CHESHIRE_ACR_RESIDUALS_CHECK=1 found, once the caller's estimations are done
inline void cheshireEpipolarReport()
{
    const CheshireEpipolarStats& s = cheshireEpipolarStats();
    if (s.residuals.load())
        ALICEVISION_LOG_INFO("cheshire: epipolar residual check: " << s.residuals.load() - s.differ.load() << " of " << s.residuals.load()
                                                                   << " residuals identical to FundamentalEpipolarDistanceError::error");
}

struct EpipolarSphericalDistanceError
"""),
]
STEP8E_RPK = [
    ("#include <aliceVision/robustEstimation/PointFittingRansacKernel.hpp>\n",
     "#include <aliceVision/robustEstimation/PointFittingRansacKernel.hpp>\n"
     "#include <aliceVision/multiview/relativePose/FundamentalError.hpp>  // cheshire: step 8e\n"
     "#include <bit>  // cheshire\n#include <cstdint>  // cheshire\n#include <type_traits>  // cheshire\n"),
    ("namespace aliceVision {\nnamespace multiview {\n\n",
     r"""namespace aliceVision {
namespace multiview {

/// cheshire (step 8e): the kernels' errors() - error() for every correspondence. FundamentalEpipolarDistanceError on a
/// Mat3Model goes through relativePose::cheshireEpipolarDistanceErrors, the same bits in a vectorised loop, when its
/// self-test passed. CHESHIRE_ACR_RESIDUALS_CHECK=1 computes both, counts the residuals that differ and keeps error()'s.
template<typename ErrorT_, typename ModelT_>
inline void cheshireKernelErrors(const ErrorT_& estimator, const ModelT_& model, const Mat& x1, const Mat& x2, std::vector<double>& errors)
{
    const std::size_t n = x1.cols();
    if constexpr (std::is_same_v<ErrorT_, relativePose::FundamentalEpipolarDistanceError> &&
                  std::is_same_v<ModelT_, robustEstimation::Mat3Model>)
    {
        if (x1.rows() == 2 && x2.rows() == 2 && std::size_t(x2.cols()) == n && relativePose::cheshireEpipolarFast())
        {
            relativePose::cheshireEpipolarDistanceErrors(model.getMatrix(), x1, x2, errors);
            if (!relativePose::cheshireEpipolarCheck())
                return;
            long long differ = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                const double e = estimator.ErrorT_::error(model, x1.col(i), x2.col(i));
                differ += std::bit_cast<std::uint64_t>(e) != std::bit_cast<std::uint64_t>(errors[i]);
                errors[i] = e;
            }
            relativePose::cheshireEpipolarStats().residuals += (long long)n;
            relativePose::cheshireEpipolarStats().differ += differ;
            return;
        }
    }
    errors.resize(n);
    for (std::size_t i = 0; i < n; ++i)
        errors[i] = estimator.ErrorT_::error(model, x1.col(i), x2.col(i));
}

"""),
    ("        const std::size_t n = PFRansacKernel::PFKernel::_x1.cols();\n"
     "        errors.resize(n);\n"
     "        for (std::size_t i = 0; i < n; ++i)\n"
     "            errors[i] = PFRansacKernel::PFKernel::_errorEstimator.error(\n"
     "              model, PFRansacKernel::PFKernel::_x1.col(i), PFRansacKernel::PFKernel::_x2.col(i));\n",
     "        // cheshire (step 8e): through cheshireKernelErrors, vectorised for the epipolar distance\n"
     "        cheshireKernelErrors(PFRansacKernel::PFKernel::_errorEstimator, model, PFRansacKernel::PFKernel::_x1,\n"
     "                             PFRansacKernel::PFKernel::_x2, errors);\n"),
    ("        const ModelT_ modelF(F);\n"
     "        const std::size_t n = PFRansacKernel::PFKernel::_x1.cols();\n"
     "        errors.resize(n);\n"
     "        for (std::size_t i = 0; i < n; ++i)\n"
     "            errors[i] = _errorEstimator.error(modelF, PFRansacKernel::PFKernel::_x1.col(i), PFRansacKernel::PFKernel::_x2.col(i));\n",
     "        const ModelT_ modelF(F);\n"
     "        // cheshire (step 8e): through cheshireKernelErrors, vectorised for the epipolar distance\n"
     "        cheshireKernelErrors(PFRansacKernel::PFKernel::_errorEstimator, modelF, PFRansacKernel::PFKernel::_x1,\n"
     "                             PFRansacKernel::PFKernel::_x2, errors);\n"),
]
STEP8E_GF = [
    ("#include <aliceVision/robustEstimation/ACRansac.hpp>  // cheshire: step 8d\n",
     "#include <aliceVision/robustEstimation/ACRansac.hpp>  // cheshire: step 8d\n"
     "#include <aliceVision/multiview/relativePose/FundamentalError.hpp>  // cheshire: step 8e\n"),
    ("    robustEstimation::cheshireAcrBoundReport();  // cheshire (step 8d): CHESHIRE_ACR_BOUND_CHECK's count\n",
     "    robustEstimation::cheshireAcrBoundReport();  // cheshire (step 8d): CHESHIRE_ACR_BOUND_CHECK's count\n"
     "    multiview::relativePose::cheshireEpipolarReport();  // cheshire (step 8e): CHESHIRE_ACR_RESIDUALS_CHECK's count\n"),
]

# 8f (0.3.8): PrepareDenseScene's EXR files deflated with libdeflate where OpenEXR uses zlib (cheshireExr.cpp.txt).
STEP8F_IO = [
    ("template<typename T>\nvoid writeImage(const std::string& path,\n                oiio::TypeDesc typeDesc,\n",
     "// cheshire (step 8f): an EXR's ZIP/ZIPS chunks deflated with libdeflate inside an ExrDeflateWriteScope (cheshireExr.cpp)\n"
     "bool cheshireWriteExrDeflate(const oiio::ImageBuf& buf, const std::string& path, const std::string& compression);\n"
     "\n"
     "template<typename T>\nvoid writeImage(const std::string& path,\n                oiio::TypeDesc typeDesc,\n"),
    ("            formatBuf.copy(*outBuf, oiio::TypeDesc::HALF);  // override format, use half instead of float\n"
     "            outBuf = &formatBuf;\n"
     "        }\n"
     "    }\n"
     "\n"
     "    // write image\n"
     "    if (!outBuf->write(tmpPath))\n",
     "            formatBuf.copy(*outBuf, oiio::TypeDesc::HALF);  // override format, use half instead of float\n"
     "            outBuf = &formatBuf;\n"
     "        }\n"
     "    }\n"
     "\n"
     "    // write image\n"
     "    // cheshire (step 8f): PrepareDenseScene's EXR files deflated with libdeflate where OpenEXR uses zlib, else OpenImageIO\n"
     "    if (!(isEXR && inExrDeflateWrite() && cheshireWriteExrDeflate(*outBuf, tmpPath, compressionMethod)) && !outBuf->write(tmpPath))\n"),
]
STEP8F_PDS = [
    ("#include <aliceVision/camera/cameraUndistortImage.hpp>\n",
     "#include <aliceVision/camera/cameraUndistortImage.hpp>\n#include <aliceVision/image/cheshireExr.hpp>  // cheshire: step 8f\n"),
    ("    ImageT image, image_ud;\n",
     "    ImageT image, image_ud;\n"
     "    image::ExrDeflateWriteScope cheshireDeflateScope;  // cheshire (step 8f): the EXR below, deflated with libdeflate where OpenEXR uses zlib\n"),
]

# 8g (0.3.8): PrepareDenseScene's undistortion on the device (hip/port/cheshireremap), AliceVision's arithmetic to the bit.
STEP8G_IMAGE_CMAKE = [
    ("    cheshireExr.hpp\n", "    cheshireExr.hpp\n    cheshireUndistort.hpp\n"),
    ("    cheshireExr.cpp\n", "    cheshireExr.cpp\n    cheshireUndistort.cpp\n"),
    ("    set(CHESHIRE_JPG_LINK CheshireJPG)\nendif()\n",
     "    set(CHESHIRE_JPG_LINK CheshireJPG)\nendif()\n"
     "# cheshire (step 8g): CheshireRemap (hip/port/cheshireremap) for PrepareDenseScene's undistortion on the device,\n"
     "# built from the Cheshire checkout with the build's GPU language and architectures\n"
     "set(CHESHIRE_REMAP_DIR \"${CMAKE_CURRENT_SOURCE_DIR}/../../../../../hip/port/cheshireremap\")\n"
     "set(CHESHIRE_REMAP_LINK \"\")\n"
     "if (ALICEVISION_HAVE_CUDA AND EXISTS \"${CHESHIRE_REMAP_DIR}/CMakeLists.txt\")\n"
     "    if (ALICEVISION_HAVE_HIP)\n"
     "        set(CHESHIREREMAP_GPU HIP CACHE STRING \"HIP or CUDA\" FORCE)\n"
     "    else()\n"
     "        set(CHESHIREREMAP_GPU CUDA CACHE STRING \"HIP or CUDA\" FORCE)\n"
     "    endif()\n"
     "    add_subdirectory(\"${CHESHIRE_REMAP_DIR}\" \"${CMAKE_CURRENT_BINARY_DIR}/cheshireremap\")\n"
     "    set(CHESHIRE_REMAP_LINK CheshireRemap)\n"
     "endif()\n"),
    ("        ${CHESHIRE_JPG_LINK}\n", "        ${CHESHIRE_JPG_LINK}\n        ${CHESHIRE_REMAP_LINK}\n"),
    ("if (CHESHIRE_JPG_LINK)\n    target_compile_definitions(aliceVision_image PRIVATE CHESHIRE_HAVE_JPG=1)\nendif()\n",
     "if (CHESHIRE_JPG_LINK)\n    target_compile_definitions(aliceVision_image PRIVATE CHESHIRE_HAVE_JPG=1)\nendif()\n"
     "if (CHESHIRE_REMAP_LINK)\n    target_compile_definitions(aliceVision_image PRIVATE CHESHIRE_HAVE_REMAP=1)  # cheshire: step 8g\nendif()\n"),
]
STEP8G_UNDISTORT = [
    ("#include <cstdlib>   // cheshire: undistortion map cache (scripts/apply_hip_patch.py, step 5h)\n",
     "#include <cstdlib>   // cheshire: undistortion map cache (scripts/apply_hip_patch.py, step 5h)\n"
     "#include <aliceVision/image/cheshireUndistort.hpp>  // cheshire: step 8g\n"
     "#include <cstring>  // cheshire\n#include <limits>  // cheshire\n#include <type_traits>  // cheshire\n"),
    ("}  // namespace cheshire_undistort\n",
     r"""// cheshire (step 8g): the map as the device remap takes it - per output pixel the source position the sampler is
// called with (Sampler2d's parameters are floats), or NaN in x where Image::contains, which truncates the double
// coordinates to int, rejects the pixel and UndistortImage leaves the fill colour. Once per map and source size.
template<typename ImageT>
inline std::shared_ptr<const std::vector<float>> deviceCoords(const std::shared_ptr<const std::vector<Vec2>>& map, int roiW, int roiH,
                                                              const ImageT& imageIn)
{
    struct Entry
    {
        const void* map;
        int w, h;
        std::shared_ptr<const std::vector<float>> coords;
    };
    static std::mutex m;
    static std::vector<Entry> entries;  // the maps themselves are never dropped (cache() above), so neither are these
    std::lock_guard<std::mutex> g(m);
    for (const Entry& e : entries)
        if (e.map == map.get() && e.w == imageIn.width() && e.h == imageIn.height())
            return e.coords;
    const std::size_t n = std::size_t(roiW) * roiH;
    auto c = std::make_shared<std::vector<float>>(2 * n);
    const Vec2* d = map->data();
    float* out = c->data();
    for (std::size_t i = 0; i < n; ++i)
    {
        if (imageIn.contains(d[i](1), d[i](0)))
        {
            const float x = d[i](0), y = d[i](1);  // as the sampler's float parameters take them
            out[2 * i] = x;
            out[2 * i + 1] = y;
        }
        else
        {
            out[2 * i] = std::numeric_limits<float>::quiet_NaN();
            out[2 * i + 1] = 0.0f;
        }
    }
    entries.push_back(Entry{map.get(), imageIn.width(), imageIn.height(), c});
    return c;
}

}  // namespace cheshire_undistort
"""),
    ("    const Vec2* cheshireLut = cheshireMap ? cheshireMap->data() : nullptr;\n#pragma omp parallel for\n",
     r"""    const Vec2* cheshireLut = cheshireMap ? cheshireMap->data() : nullptr;
    // cheshire (step 8g): inside PrepareDenseScene's DeviceUndistortScope an RGBA float image is remapped on the device
    // (hip/port/cheshireremap), the loop below operation for operation; CHESHIRE_UNDISTORT_DEVICE_CHECK=1 also runs the
    // loop, compares, and keeps its pixels
    image::Image<T> cheshireDevice;
    bool cheshireCompare = false;
    if constexpr (std::is_same_v<T, image::RGBAfColor>)
    {
        if (cheshireLut && image::inDeviceUndistort() && image::cheshireRemapDeviceEnabled())
        {
            const auto coords = cheshire_undistort::deviceCoords(cheshireMap, widthRoi, heightRoi, imageIn);
            const float fill[4] = {fillcolor.r(), fillcolor.g(), fillcolor.b(), fillcolor.a()};
            if (image::cheshireRemapOnDevice(coords.get(), coords->data(), widthRoi, heightRoi, reinterpret_cast<const float*>(imageIn.data()),
                                              imageIn.width(), imageIn.height(), fill, reinterpret_cast<float*>(image_ud.data())))
            {
                if (!image::cheshireRemapDeviceCheck())
                    return;
                cheshireDevice = image_ud;
                image_ud.fill(fillcolor);
                cheshireCompare = true;
            }
        }
    }
#pragma omp parallel for
"""),
    ("                image_ud(y, x) = sampler(imageIn, disto_pix(1), disto_pix(0));\n            }\n        }\n    }\n}\n\n}  // namespace camera\n",
     "                image_ud(y, x) = sampler(imageIn, disto_pix(1), disto_pix(0));\n            }\n        }\n    }\n"
     "    if constexpr (std::is_same_v<T, image::RGBAfColor>)\n"
     "    {\n"
     "        if (cheshireCompare)  // cheshire (step 8g): the device's pixels against the loop's\n"
     "            image::cheshireRemapCheckCount(std::memcmp(cheshireDevice.data(), image_ud.data(), sizeof(T) * std::size_t(widthRoi) * heightRoi) == 0);\n"
     "    }\n"
     "}\n\n}  // namespace camera\n"),
]
STEP8G_PDS = [
    ("#include <aliceVision/image/cheshireExr.hpp>  // cheshire: step 8f\n",
     "#include <aliceVision/image/cheshireExr.hpp>  // cheshire: step 8f\n#include <aliceVision/image/cheshireUndistort.hpp>  // cheshire: step 8g\n"),
    ("    image::ExrDeflateWriteScope cheshireDeflateScope;  // cheshire (step 8f): the EXR below, deflated with libdeflate where OpenEXR uses zlib\n",
     "    image::ExrDeflateWriteScope cheshireDeflateScope;  // cheshire (step 8f): the EXR below, deflated with libdeflate where OpenEXR uses zlib\n"
     "    image::DeviceUndistortScope cheshireUndistortScope;  // cheshire (step 8g): the undistortion below on the device, the same bits\n"),
]

# 9a (after 0.3.9): NACRANSAC, the AC-RANSAC of the new SfM nodes, takes 8d's bound and the key sort. NACRANSAC uses its
# residuals as they are where ACRANSAC takes their square roots, so 8d's buckets get a table without the root.
STEP9A_ACR = [
    ("    /// below log10(sqrt(e) + FLT_EPSILON) for every e in the bucket: its value at the lower edge, less 1e-12\n"
     "    double g[count];\n"
     "    CheshireAcrBuckets()\n"
     "    {\n"
     "        for (int b = 0; b < count; ++b)\n"
     "        {\n"
     "            const double edge = b == 0 ? 0.0 : std::bit_cast<double>(std::uint64_t(u0 + b - 1) << shift);\n"
     "            g[b] = std::log10(std::sqrt(edge) + double(std::numeric_limits<float>::epsilon())) - 1e-12;\n",
     "    /// below log10(sqrt(e) + FLT_EPSILON) for every e in the bucket - ACRANSAC's squared residuals - or, with root\n"
     "    /// false, below log10(e + FLT_EPSILON) - NACRANSAC's, which bestNFA2 takes as they are (step 9a): the value at the\n"
     "    /// lower edge, less 1e-12\n"
     "    double g[count];\n"
     "    explicit CheshireAcrBuckets(bool root = true)\n"
     "    {\n"
     "        for (int b = 0; b < count; ++b)\n"
     "        {\n"
     "            const double edge = b == 0 ? 0.0 : std::bit_cast<double>(std::uint64_t(u0 + b - 1) << shift);\n"
     "            g[b] = std::log10((root ? std::sqrt(edge) : edge) + double(std::numeric_limits<float>::epsilon())) - 1e-12;\n"),
    ("                                  double minNFA)\n"
     "{\n"
     "    using B = CheshireAcrBuckets;\n"
     "    static const B buckets;\n",
     "                                  double minNFA,\n"
     "                                  bool root = true)  // cheshire (step 9a): false for NACRANSAC's residuals, used as they are\n"
     "{\n"
     "    using B = CheshireAcrBuckets;\n"
     "    static const B rooted(true), plain(false);  // cheshire (step 9a)\n"
     "    const B& buckets = root ? rooted : plain;\n"),
]
STEP9A_NACR = [
    ("inline ErrorIndex bestNFA2(int startIndex, //number of point required for estimation\n"
     "                          double logalpha0,\n"
     "                          const std::vector<ErrorIndex>& e,\n",
     "template<typename ResidualT>  // cheshire (step 9a): ErrorIndex, or a bare residual key\n"
     "inline ErrorIndex bestNFA2(int startIndex, //number of point required for estimation\n"
     "                          double logalpha0,\n"
     "                          const std::vector<ResidualT>& e,\n"),
    ("  for(size_t k = startIndex + 1; k <= n && e[k - 1].first <= maxThreshold; ++k)\n"
     "  {\n"
     "    double residual = e[k - 1].first + std::numeric_limits<float>::epsilon();\n",
     "  for(size_t k = startIndex + 1; k <= n && acrResidual(e[k - 1]) <= maxThreshold; ++k)  // cheshire (step 9a): acrResidual\n"
     "  {\n"
     "    double residual = acrResidual(e[k - 1]) + std::numeric_limits<float>::epsilon();\n"),
    ("    std::vector<double> vec_residuals_(nData);\n",
     "    std::vector<double> vec_residuals_(nData);\n"
     "    // cheshire (step 9a): residual bits, sorted for a model the bound does not skip; see cheshireRadixSortResiduals\n"
     "    std::vector<std::uint64_t> vec_keys(nData), vec_keysScratch;\n"
     "    const bool cheshirePairSort = ::cheshire::env::flag(\"CHESHIRE_ACR_PAIRSORT\");\n"),
    ("    makelogcombi(sizeSample, nData, vec_logc_k, vec_logc_n);\n",
     "    makelogcombi(sizeSample, nData, vec_logc_k, vec_logc_n);\n"
     "    // cheshire (step 9a): what 8d's bound on each model's NFA needs of this call\n"
     "    const CheshireAcrBoundSetup cheshireBound =\n"
     "      cheshireAcrBoundSetup(sizeSample, kernel.logalpha0(), loge0, kernel.errorVectorDimension(), vec_logc_n, vec_logc_k);\n"),
    (r"""            if(bACRansacMode)
            {
                for(size_t i = 0; i < nData; ++i)
                {
                    const double error = vec_residuals_[i];
                    vec_residuals[i] = ErrorIndex(error, i);
                }
                std::sort(vec_residuals.begin(), vec_residuals.end());

                // Most meaningful discrimination inliers/outliers
                const ErrorIndex best = bestNFA2(sizeSample, kernel.logalpha0(), vec_residuals, loge0, maxThreshold,
                                                vec_logc_n, vec_logc_k, kernel.errorVectorDimension());

                if(best.first < minNFA /*&& vec_residuals[best.second-1].first < errorMax*/)
                {
                    // A better model was found
                    better = true;
""", r"""            if(bACRansacMode)
            {
                // cheshire (step 9a): 8d for NACRANSAC. The bound on the unsorted residuals skips the sort and the scan
                // of a model that cannot beat minNFA. bestNFA2 reads residuals only, so a model the bound does not skip
                // sorts its 8-byte residual bits instead of the (residual, index) pairs. A negative, -0.0 or NaN
                // residual, whose order the bits do not give, sorts the pairs as upstream does, and so does every model
                // under CHESHIRE_ACR_PAIRSORT=1. A better model sorts the pairs too, for its inliers' order.
                ErrorIndex best;
                bool cheshirePairsSorted = false;
                const bool cheshireSkip = !cheshirePairSort &&
                                          cheshireAcrCannotBeat(cheshireBound, vec_residuals_, sizeSample, kernel.logalpha0(), loge0,
                                                                maxThreshold, kernel.errorVectorDimension(), minNFA, false);
                if (!cheshirePairSort && cheshireAcrBoundCheck())
                    ++cheshireAcrBoundStats().models;
                if (!cheshireSkip || cheshireAcrBoundCheck())
                {
                    bool cheshireOdd = cheshirePairSort;
                    for (size_t i = 0; i < nData && !cheshireOdd; ++i)
                    {
                        vec_keys[i] = std::bit_cast<std::uint64_t>(vec_residuals_[i]);
                        cheshireOdd = vec_keys[i] > 0x7FF0000000000000ull;  // negative, -0.0 or NaN
                    }
                    if (cheshireOdd)
                    {
                        if (!cheshirePairSort)  // CHESHIRE_ACR_NANLOG=1 reports how many arrays took the pairs
                            cheshireAcrDeferred().fetch_add(1, std::memory_order_relaxed);
                        for(size_t i = 0; i < nData; ++i)
                        {
                            const double error = vec_residuals_[i];
                            vec_residuals[i] = ErrorIndex(error, i);
                        }
                        std::sort(vec_residuals.begin(), vec_residuals.end());
                        cheshirePairsSorted = true;

                        // Most meaningful discrimination inliers/outliers
                        best = bestNFA2(sizeSample, kernel.logalpha0(), vec_residuals, loge0, maxThreshold,
                                        vec_logc_n, vec_logc_k, kernel.errorVectorDimension());
                    }
                    else
                    {
                        cheshireRadixSortResiduals(vec_keys, vec_keysScratch);
                        best = bestNFA2(sizeSample, kernel.logalpha0(), vec_keys, loge0, maxThreshold,
                                        vec_logc_n, vec_logc_k, kernel.errorVectorDimension());
                    }
                    if (cheshireSkip)
                        cheshireAcrBoundCompare(best, minNFA);
                }
                if (cheshireSkip)
                    best = ErrorIndex(std::numeric_limits<double>::infinity(), sizeSample);  // not below minNFA

                if(best.first < minNFA /*&& vec_residuals[best.second-1].first < errorMax*/)
                {
                    // A better model was found
                    // cheshire (step 9a): the inliers below come out in (residual, index) order, which the key sort
                    // does not carry; the pairs are sorted here, for the few models that reach this branch
                    if (!cheshirePairsSorted)
                    {
                        for(size_t i = 0; i < nData; ++i)
                            vec_residuals[i] = ErrorIndex(vec_residuals_[i], i);
                        std::sort(vec_residuals.begin(), vec_residuals.end());
                    }
                    better = true;
"""),
]
# SfMExpanding's resections run in the sfm library, and on Windows every module has its own copy of an inline function's
# statics, so the count is reported from there, not from the program's main.
STEP9A_EXPPROC = [
    ("#include <aliceVision/system/Logger.hpp>\n",
     "#include <aliceVision/system/Logger.hpp>\n#include <aliceVision/robustEstimation/ACRansac.hpp>  // cheshire: step 9a\n"),
    ("    ALICEVISION_LOG_INFO(\"ExpansionProcess end\");\n",
     "    ALICEVISION_LOG_INFO(\"ExpansionProcess end\");\n"
     "    robustEstimation::cheshireAcrBoundReport();  // cheshire (step 9a): CHESHIRE_ACR_BOUND_CHECK's count, from the library that resects\n"),
]
STEP9A_RPE = [
    ("    of.close();\n\n    return EXIT_SUCCESS;\n}\n",
     "    of.close();\n\n"
     "    robustEstimation::cheshireAcrBoundReport();  // cheshire (step 9a): CHESHIRE_ACR_BOUND_CHECK's count\n\n"
     "    return EXIT_SUCCESS;\n}\n"),
]

# 9b (after 0.3.9): NACRANSAC's iterations in speculative batches on every core when its caller runs on one thread, with
# the loop's answer, generator state included. SfMExpanding's single-view rounds stop opening a parallel region, so the
# resection is that caller. Anchors are 9a's text.
STEP9B_NACR = [
    ("#include \"ACRansac.hpp\"\n",
     "#include \"ACRansac.hpp\"\n"
     "#include <aliceVision/alicevision_omp.hpp>  // cheshire: step 9b\n"
     "#include <cstring>  // cheshire\n#include <optional>  // cheshire\n"),
    ("template <typename Kernel>\nstd::pair<double, double> NACRANSAC(const Kernel& kernel, std::mt19937& randomNumberGenerator,\n",
     r"""// cheshire (step 9b, after 0.3.9): NACRANSAC's iterations on every core, with the loop's answer. SfMExpanding resects one
// view per round most of the time (28 of 30 rounds on 41 views), so one thread ran the 50,000 iterations while the others
// waited. The iterations depend on each other only through what taking a model changes: the sampling pool (a better model
// with a negative NFA, or the reserve's start), the a-contrario mode (switched on once), the iteration count and minNFA.
// So a batch of iterations draws its samples in order from the generator, saving its state after each draw; fits and
// scores the models on every core - the residuals, then 8d's bound against minNFA as the batch began, or the key sort
// and bestNFA2; and then takes the results one iteration after another as the loop does. A model that beats minNFA has
// its residuals computed again for the pairs, and a skip stays right, since minNFA only falls. When an iteration changes
// the pool, the mode or the count, the batch's later iterations are dropped and the generator goes back to its state
// after that iteration's draw, so every draw is the loop's. Batches start one iteration per thread and double, up to
// eight, while nothing changes. Only outside an active parallel region and with more than one thread: SfMExpanding's
// single-view rounds; RelativePoseEstimating's pairs already run one per thread. CHESHIRE_ACR_BATCH=0 keeps the loop;
// CHESHIRE_ACR_BATCH_CHECK=1 runs the loop as well, from the generator's state at the call, and compares everything
// both return, the generator's state after included.
inline bool& cheshireNacrInCheck()
{
    static thread_local bool on = false;
    return on;
}

inline bool cheshireNacrBatchCheck()
{
    static const bool on = ::cheshire::env::flag("CHESHIRE_ACR_BATCH_CHECK");
    return on;
}

struct CheshireNacrBatchStats
{
    std::atomic<long long> calls{0}, same{0};
    std::atomic<bool> announced{false};
};

inline CheshireNacrBatchStats& cheshireNacrBatchStats()
{
    static CheshireNacrBatchStats s;
    return s;
}

/// Whether this call can batch: on, not the check's own run of the loop, and the only thread of its caller
inline bool cheshireNacrBatchUsable()
{
#if ALICEVISION_IS_DEFINED(ALICEVISION_HAVE_OPENMP)
    static const bool on = ::cheshire::env::flag("CHESHIRE_ACR_BATCH", true);
    if (!on || cheshireNacrInCheck() || omp_in_parallel() || omp_get_max_threads() < 2)
        return false;
    CheshireNacrBatchStats& st = cheshireNacrBatchStats();
    if (!st.announced.load(std::memory_order_relaxed) && !st.announced.exchange(true))
        ALICEVISION_LOG_INFO("cheshire: NACRANSAC runs its iterations in batches on every core when its caller runs on one thread, "
                             "with the loop's answer (CHESHIRE_ACR_BATCH=0 for the loop, CHESHIRE_ACR_BATCH_CHECK=1 to compare)");
    return true;
#else
    return false;
#endif
}

/// cheshire (step 9b): what CHESHIRE_ACR_BATCH_CHECK=1 found, once the caller's estimations are done (called from the
/// module that ran them: on Windows each module has its own copy of these statics)
inline void cheshireNacrBatchReport()
{
    const CheshireNacrBatchStats& s = cheshireNacrBatchStats();
    if (s.calls.load())
        ALICEVISION_LOG_INFO("cheshire: NACRANSAC batch check: " << s.same.load() << " of " << s.calls.load()
                             << " calls returned the loop's model, inliers, error and NFA, and left the generator where the loop leaves it");
}

/// Bit for bit: a robustEstimation::MatrixModel, an Eigen matrix, or nothing to compare
template <typename M>
inline bool cheshireNacrSameModel(const M& a, const M& b)
{
    if constexpr (requires { a.getMatrix().data(); })
        return a.getMatrix().size() == b.getMatrix().size() &&
               std::memcmp(a.getMatrix().data(), b.getMatrix().data(), sizeof(*a.getMatrix().data()) * a.getMatrix().size()) == 0;
    else if constexpr (requires { a.data(); a.size(); })
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), sizeof(*a.data()) * a.size()) == 0;
    else
        return true;
}

inline bool cheshireNacrSameBits(double a, double b) { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); }

/// One thread's buffers: a model's residuals, their keys for the sort, and the pairs for an odd array
struct CheshireNacrScratch
{
    std::vector<double> residuals;
    std::vector<std::uint64_t> keys, keysScratch;
    std::vector<ErrorIndex> pairs;
};

/// NACRANSAC's loop state, which the batches read and change as the loop does
template <typename Kernel>
struct CheshireNacrState
{
    const Kernel& kernel;
    std::mt19937& rng;
    std::vector<size_t>& vec_inliers;
    typename Kernel::ModelT* model;
    std::size_t& nIter;
    std::size_t& nIterReserve;
    bool& bACRansacMode;
    std::vector<size_t>& vec_index;
    double& minNFA;
    double& errorMax;
    std::vector<ErrorIndex>& vec_residuals;
    std::vector<double>& vec_residuals_;
    std::size_t sizeSample;
    std::size_t nData;
    double maxThreshold;
    double loge0;
    const std::vector<float>& vec_logc_n;
    const std::vector<float>& vec_logc_k;
    const CheshireAcrBoundSetup& bound;
    bool pairSort;
};

/// The a-contrario score of sc.residuals against minNFA, by step 9a's path: the bound, then the key sort and bestNFA2, or
/// the pairs for a negative, -0.0 or NaN residual. A skipped model scores (inf, sizeSample), as in the loop.
template <typename Kernel>
ErrorIndex cheshireNacrScore(const CheshireNacrState<Kernel>& st, CheshireNacrScratch& sc, double minNFA)
{
    const Kernel& kernel = st.kernel;
    const bool skip = !st.pairSort && cheshireAcrCannotBeat(st.bound, sc.residuals, st.sizeSample, kernel.logalpha0(), st.loge0,
                                                            st.maxThreshold, kernel.errorVectorDimension(), minNFA, false);
    if (!st.pairSort && cheshireAcrBoundCheck())
        ++cheshireAcrBoundStats().models;
    ErrorIndex best(std::numeric_limits<double>::infinity(), st.sizeSample);
    if (!skip || cheshireAcrBoundCheck())
    {
        bool odd = st.pairSort;
        for (std::size_t i = 0; i < st.nData && !odd; ++i)
        {
            sc.keys[i] = std::bit_cast<std::uint64_t>(sc.residuals[i]);
            odd = sc.keys[i] > 0x7FF0000000000000ull;  // negative, -0.0 or NaN
        }
        if (odd)
        {
            if (!st.pairSort)
                cheshireAcrDeferred().fetch_add(1, std::memory_order_relaxed);
            for (std::size_t i = 0; i < st.nData; ++i)
                sc.pairs[i] = ErrorIndex(sc.residuals[i], i);
            std::sort(sc.pairs.begin(), sc.pairs.end());
            best = bestNFA2(st.sizeSample, kernel.logalpha0(), sc.pairs, st.loge0, st.maxThreshold, st.vec_logc_n, st.vec_logc_k,
                            kernel.errorVectorDimension());
        }
        else
        {
            cheshireRadixSortResiduals(sc.keys, sc.keysScratch);
            best = bestNFA2(st.sizeSample, kernel.logalpha0(), sc.keys, st.loge0, st.maxThreshold, st.vec_logc_n, st.vec_logc_k,
                            kernel.errorVectorDimension());
        }
        if (skip)
            cheshireAcrBoundCompare(best, minNFA);
    }
    if (skip)
        best = ErrorIndex(std::numeric_limits<double>::infinity(), st.sizeSample);  // not below minNFA
    return best;
}

/// One model of a batch: its inliers below maxThreshold out of a-contrario mode, and its score if it was scored
struct CheshireNacrModelScore
{
    std::size_t nInlier = 0;
    bool scored = false;
    ErrorIndex best{std::numeric_limits<double>::infinity(), 0};
};

/// NACRANSAC's main loop in speculative batches; leaves st as the loop leaves it
template <typename Kernel>
void cheshireNacrBatches(CheshireNacrState<Kernel>& st)
{
    using ModelT = typename Kernel::ModelT;
    struct Iteration
    {
        std::vector<std::size_t> sample;
        std::vector<ModelT> models;
        std::vector<CheshireNacrModelScore> scores;
        std::mt19937 rngAfter;  // the generator after this iteration's draw
    };
    const int threads = omp_get_max_threads();
    std::vector<CheshireNacrScratch> scratch(threads);
    for (CheshireNacrScratch& sc : scratch)
    {
        sc.residuals.resize(st.nData);
        sc.keys.resize(st.nData);
        sc.pairs.resize(st.nData);
    }
    const std::size_t widest = std::size_t(threads) * 8;
    std::vector<Iteration> batch(widest);
    std::size_t width = std::size_t(threads);
    std::size_t iter = 0;
    while (iter < st.nIter)
    {
        const std::size_t n = std::min(width, st.nIter - iter);
        const bool acMode = st.bACRansacMode;
        const double minNFA0 = st.minNFA;
        // the draws, in order, as the loop makes them
        for (std::size_t b = 0; b < n; ++b)
        {
            Iteration& it = batch[b];
            if (acMode)
                uniformSample(st.rng, st.sizeSample, st.vec_index, it.sample);
            else
                uniformSample(st.rng, st.sizeSample, st.nData, it.sample);
            it.rngAfter = st.rng;
        }
        // the models and their scores, on every core
#pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < int(n); ++b)
        {
            Iteration& it = batch[b];
            CheshireNacrScratch& sc = scratch[omp_get_thread_num()];
            it.models.clear();
            st.kernel.fit(it.sample, it.models);
            it.scores.assign(it.models.size(), CheshireNacrModelScore());
            for (std::size_t k = 0; k < it.models.size(); ++k)
            {
                CheshireNacrModelScore& s = it.scores[k];
                st.kernel.errors(it.models[k], sc.residuals);
                if (!acMode)
                {
                    for (std::size_t i = 0; i < st.nData; ++i)
                        s.nInlier += sc.residuals[i] <= st.maxThreshold;
                    if (!(s.nInlier > 2.5 * st.sizeSample))
                        continue;  // the loop scores it only once the mode is on
                }
                s.scored = true;
                s.best = cheshireNacrScore(st, sc, minNFA0);
            }
        }
        // the iterations in order, as the loop takes them
        std::size_t next = iter + n;
        for (std::size_t b = 0; b < n; ++b)
        {
            const std::size_t j = iter + b;
            Iteration& it = batch[b];
            bool better = false, changed = false;
            for (std::size_t k = 0; k < it.models.size(); ++k)
            {
                const CheshireNacrModelScore& s = it.scores[k];
                if (!st.bACRansacMode && s.nInlier > 2.5 * st.sizeSample)  // does the model is meaningful
                {
                    st.bACRansacMode = true;
                    changed = true;  // the batch's later iterations were scored out of the mode
                }
                if (!st.bACRansacMode)
                    continue;
                ErrorIndex best = s.best;
                if (!s.scored)  // a model after the one that switched the mode on: the loop scores it now
                {
                    st.kernel.errors(it.models[k], scratch[0].residuals);
                    best = cheshireNacrScore(st, scratch[0], st.minNFA);
                }
                if (best.first < st.minNFA)
                {
                    // A better model was found: its residuals again, and the pairs for its inliers' order
                    st.kernel.errors(it.models[k], st.vec_residuals_);
                    for (std::size_t i = 0; i < st.nData; ++i)
                        st.vec_residuals[i] = ErrorIndex(st.vec_residuals_[i], i);
                    std::sort(st.vec_residuals.begin(), st.vec_residuals.end());
                    better = true;
                    st.minNFA = best.first;
                    st.vec_inliers.resize(best.second);
                    for (std::size_t i = 0; i < best.second; ++i)
                        st.vec_inliers[i] = st.vec_residuals[i].second;
                    st.errorMax = st.vec_residuals[best.second - 1].first;  // Error threshold
                    if (st.model)
                        *st.model = it.models[k];
                }
            }
            // Early exit test -> no meaningful model found after nIterReserve*2 iterations
            if (!st.bACRansacMode && j > st.nIterReserve * 2)
            {
                st.rng = it.rngAfter;
                return;
            }
            // ACRANSAC optimization: draw samples among best set of inliers so far
            if (st.bACRansacMode && ((better && st.minNFA < 0) || (j + 1 == st.nIter && st.nIterReserve)))
            {
                if (st.vec_inliers.empty())
                {
                    // No model found at all so far
                    ++st.nIter;  // Continue to look for any model, even not meaningful
                    --st.nIterReserve;
                }
                else
                {
                    st.vec_index = st.vec_inliers;
                    if (st.nIterReserve)
                    {
                        st.nIter = j + 1 + st.nIterReserve;
                        st.nIterReserve = 0;
                    }
                }
                changed = true;
            }
            if (changed)
            {
                // the batch's later iterations drew from a pool, or were scored in a mode, the loop has left
                st.rng = it.rngAfter;
                next = j + 1;
                break;
            }
        }
        width = next == iter + n ? std::min(width * 2, widest) : std::size_t(threads);
        iter = next;
    }
}

""" + "template <typename Kernel>\nstd::pair<double, double> NACRANSAC(const Kernel& kernel, std::mt19937& randomNumberGenerator,\n"),
    ("    vec_inliers.clear();\n\n    const std::size_t sizeSample = kernel.getMinimumNbRequiredSamples();\n",
     "    vec_inliers.clear();\n"
     "    // cheshire (step 9b): batches when the caller runs on one thread; CHESHIRE_ACR_BATCH_CHECK=1 keeps the generator's\n"
     "    // state at the call, for the loop's run\n"
     "    const bool cheshireBatch = cheshireNacrBatchUsable();\n"
     "    std::optional<std::mt19937> cheshireRngIn;\n"
     "    if (cheshireBatch && cheshireNacrBatchCheck())\n"
     "        cheshireRngIn = randomNumberGenerator;\n"
     "    const std::size_t cheshireNIterIn = nIter;\n"
     "\n    const std::size_t sizeSample = kernel.getMinimumNbRequiredSamples();\n"),
    ("    // Main estimation loop.\n    for(std::size_t iter = 0; iter < nIter; ++iter)\n",
     "    if (cheshireBatch)  // cheshire (step 9b): the loop below, in batches on every core\n"
     "    {\n"
     "        CheshireNacrState<Kernel> cheshireState{kernel, randomNumberGenerator, vec_inliers, model, nIter, nIterReserve,\n"
     "                                                bACRansacMode, vec_index, minNFA, errorMax, vec_residuals, vec_residuals_,\n"
     "                                                sizeSample, nData, maxThreshold, loge0, vec_logc_n, vec_logc_k,\n"
     "                                                cheshireBound, cheshirePairSort};\n"
     "        cheshireNacrBatches(cheshireState);\n"
     "    }\n"
     "    else\n"
     "    // Main estimation loop.\n    for(std::size_t iter = 0; iter < nIter; ++iter)\n"),
    ("    if(minNFA >= 0)\n    {\n        vec_inliers.clear();\n    }\n\n    return std::make_pair(errorMax, minNFA);\n}\n",
     r"""    if(minNFA >= 0)
    {
        vec_inliers.clear();
    }

    // cheshire (step 9b): CHESHIRE_ACR_BATCH_CHECK=1: the loop's answer from the generator's state at the call, and the
    // state it leaves, against the batches'
    if (cheshireRngIn)
    {
        std::mt19937 rngLoop = *cheshireRngIn;
        std::vector<size_t> inliersLoop;
        typename Kernel::ModelT modelLoop{};
        cheshireNacrInCheck() = true;
        const std::pair<double, double> loop = NACRANSAC(kernel, rngLoop, inliersLoop, cheshireNIterIn, model ? &modelLoop : nullptr, precision);
        cheshireNacrInCheck() = false;
        const bool same = cheshireNacrSameBits(loop.first, errorMax) && cheshireNacrSameBits(loop.second, minNFA) &&
                          inliersLoop == vec_inliers && rngLoop == randomNumberGenerator &&
                          (!model || cheshireNacrSameModel(modelLoop, *model));
        CheshireNacrBatchStats& cheshireStats = cheshireNacrBatchStats();
        ++cheshireStats.calls;
        if (same)
            ++cheshireStats.same;
        else
            ALICEVISION_LOG_WARNING("cheshire: NACRANSAC batch check: the batches' answer differs from the loop's (" << vec_inliers.size()
                                    << " against " << inliersLoop.size() << " inliers, NFA " << minNFA << " against " << loop.second << ")");
    }

    return std::make_pair(errorMax, minNFA);
}
"""),
]
# The resection's parallel loop over a round's views: a single view runs outside a parallel region, so its NACRANSAC
# batches on every core. Each view has its own generator, so the views' results do not depend on it.
STEP9B_CHUNK = [
    ("    ALICEVISION_LOG_INFO(\"Resection start\");\n    #pragma omp parallel for\n",
     "    ALICEVISION_LOG_INFO(\"Resection start\");\n"
     "    // cheshire (step 9b): one view runs outside a parallel region, so its resection's NACRANSAC can use every core\n"
     "    #pragma omp parallel for if (viewsChunk.size() > 1)\n"),
]
STEP9B_EXPPROC = [
    ("#include <aliceVision/robustEstimation/ACRansac.hpp>  // cheshire: step 9a\n",
     "#include <aliceVision/robustEstimation/ACRansac.hpp>  // cheshire: step 9a\n"
     "#include <aliceVision/robustEstimation/NACRansac.hpp>  // cheshire: step 9b\n"),
    ("    robustEstimation::cheshireAcrBoundReport();  // cheshire (step 9a): CHESHIRE_ACR_BOUND_CHECK's count, from the library that resects\n",
     "    robustEstimation::cheshireAcrBoundReport();  // cheshire (step 9a): CHESHIRE_ACR_BOUND_CHECK's count, from the library that resects\n"
     "    robustEstimation::cheshireNacrBatchReport();  // cheshire (step 9b): CHESHIRE_ACR_BATCH_CHECK's count\n"),
]

# 9c (after 0.3.9): 5n's generator per task for the new engine's triangulation. SfmTriangulation::process triangulates
# the tracks on every core, and every track's LO-RANSAC drew from the caller's one generator, so the draws followed
# thread timing and SfMExpanding differed from run to run.
STEP9C_TRI_HPP = [
    ("    const double _maxError;\n};\n",
     "    const double _maxError;\n"
     "    std::uint64_t _cheshirePass = 0;  // cheshire (step 9c): process()'s calls so far, the pass of its tracks' generators\n"
     "};\n"),
]
STEP9C_TRI_CPP = [
    ("#include <aliceVision/camera/camera.hpp>\n",
     "#include <aliceVision/camera/camera.hpp>\n#include <aliceVision/sfm/deterministic.hpp>  // cheshire: step 9c\n"),
    ("    #pragma omp parallel for\n    for(int pos = 0; pos < viewTracksVector.size(); pos++)\n    {\n"
     "        const std::size_t trackId = viewTracksVector[pos];\n",
     r"""    // cheshire (step 9c): 5n's generator per task, for the new engine. Every track's LO-RANSAC drew from the caller's
    // one generator inside this OpenMP loop, so a track's samples followed thread timing and SfMExpanding differed from
    // run to run. Each track now draws from its own generator, derived from (the caller's seed, 2 = triangulation, the
    // track, this call's pass): the same samples on any thread and in any order. The seed is the caller's generator's
    // first draw, taken from a copy, so the caller's generator is left as it was. CHESHIRE_SFM_TASK_SEED=0 restores the
    // shared generator.
    unsigned cheshireSeed = 0;
    {
        std::mt19937 cheshireProbe = randomNumberGenerator;
        cheshireSeed = cheshireProbe();
    }
    const std::uint64_t cheshirePass = _cheshirePass++;

    #pragma omp parallel for
    for(int pos = 0; pos < viewTracksVector.size(); pos++)
    {
        const std::size_t trackId = viewTracksVector[pos];
        std::mt19937 cheshireTaskGenerator = cheshire::taskGenerator(cheshireSeed, 2, trackId, cheshirePass);  // cheshire (step 9c)
        std::mt19937& cheshireGenerator = cheshire::taskSeedEnabled() ? cheshireTaskGenerator : randomNumberGenerator;
"""),
    ("processTrackWithPointFetcher(sfmData, track, randomNumberGenerator, trackViewsFiltered, result)",
     "processTrackWithPointFetcher(sfmData, track, cheshireGenerator, trackViewsFiltered, result)"),
    ("processTrackWithPrior(sfmData, track, randomNumberGenerator, trackViewsFiltered, result)",
     "processTrackWithPrior(sfmData, track, cheshireGenerator, trackViewsFiltered, result)"),
    ("processTrack(sfmData, track, randomNumberGenerator, trackViewsFiltered, result)",
     "processTrack(sfmData, track, cheshireGenerator, trackViewsFiltered, result)"),
]

# 9d (after 0.3.9): ExportImages, the new chain's PrepareDenseScene, takes PrepareDenseScene's treatment: one image per
# thread (4k), the EXR written with ZIP at level 1 (5y/6f) and deflated with libdeflate where OpenEXR uses zlib (8f).
STEP9D_EXPORT = [
    ("#include <aliceVision/camera/IntrinsicScaleOffsetDisto.hpp>\n",
     "#include <aliceVision/camera/IntrinsicScaleOffsetDisto.hpp>\n#include <aliceVision/image/cheshireExr.hpp>  // cheshire: step 9d\n"),
    ("/**\n * @Brief process an image such that they appear captured by a new virtual intrinsic\n",
     r"""// cheshire (step 9d): the EXR compression of the exported images, as 5y and 6f chose it for PrepareDenseScene's: ZIP at
// level 1, sixteen lines per zlib stream where upstream's default (Auto, which OpenImageIO writes as ZIPS) has one, for
// a cheaper write and read and the same pixels. CHESHIRE_EXPORT_EXR_COMPRESSION=method[:level] names another;
// "default" leaves upstream's options, and so upstream's files.
static void cheshireExportCompression(image::ImageWriteOptions& o)
{
    static const std::string method = [] {
        const std::string m = ::cheshire::env::text("CHESHIRE_EXPORT_EXR_COMPRESSION", "zip:1");
        ALICEVISION_LOG_INFO("cheshire: exported images written with EXR compression '" << m
                             << "' (CHESHIRE_EXPORT_EXR_COMPRESSION=method[:level] to change, default for upstream's)");
        return m;
    }();
    if (method == "default")
        return;
    const std::size_t colon = method.find(':');
    o.exrCompressionMethod(image::EImageExrCompression_stringToEnum(method.substr(0, colon)));
    if (colon != std::string::npos)
        o.exrCompressionLevel(std::atoi(method.c_str() + colon + 1));
}

/**
 * @Brief process an image such that they appear captured by a new virtual intrinsic
"""),
    ("    image::Image<image::RGBAfColor> image;\n    image::Image<image::RGBAfColor> image_ud;\n",
     "    image::Image<image::RGBAfColor> image;\n    image::Image<image::RGBAfColor> image_ud;\n"
     "    image::ExrDeflateWriteScope cheshireDeflateScope;  // cheshire (step 9d): the EXR below, deflated with libdeflate (8f)\n"),
    ("        writeOptions.storageDataType(storageDataType);\n",
     "        writeOptions.storageDataType(storageDataType);\n"
     "        cheshireExportCompression(writeOptions);  // cheshire (step 9d)\n"),
    ("    for (int posImage = 0; posImage < countElements; posImage++)\n",
     r"""    // cheshire (step 9d): one image per thread on every core, as 4k has PrepareDenseScene do (upstream: one image at a
    // time, the warp's rows on the cores). Every iteration reads and writes only its own view and files.
    // CHESHIRE_EXPORT_THREADS sets the thread count.
    int cheshireThreads = omp_get_max_threads();
    cheshireThreads = std::max(1, int(::cheshire::env::integer("CHESHIRE_EXPORT_THREADS", cheshireThreads)));
    ALICEVISION_LOG_INFO("cheshire: images exported " << cheshireThreads << " at a time, one per thread (CHESHIRE_EXPORT_THREADS to change)");
#pragma omp parallel for num_threads(cheshireThreads) schedule(dynamic)
    for (int posImage = 0; posImage < int(countElements); posImage++)
"""),
]

# 9e (after 0.3.9): dataio/json.hpp's map conversions took the JSON arrays by value, so loading a tracks file copied its
# whole DOM, then every [key, value] pair again. Each new SfM node that reads the tracks (RelativePoseEstimating once per
# chunk, SfMBootStrapping, SfMExpanding) paid for that. By reference, the same values in the same order.
STEP9E_JSON = [
    ("    const boost::json::array obj = jv.as_array();\n",
     "    const boost::json::array& obj = jv.as_array();  // cheshire (step 9e): by reference, not a copy of the array\n"),
    ("        const boost::json::array inner = item.as_array();\n",
     "        const boost::json::array& inner = item.as_array();  // cheshire (step 9e)\n"),
]


# 9g (after 0.3.9): ExportImages built the warp's map, one source pixel per output pixel, for every image. Every image of
# a camera has the same map, so it is built once before the images, by the function that builds the per-image one.
STEP9G_EXPORT = [
    ("#include <aliceVision/image/cheshireExr.hpp>  // cheshire: step 9d\n",
     "#include <aliceVision/image/cheshireExr.hpp>  // cheshire: step 9d\n"
     "#include <map>  // cheshire: step 9g\n#include <memory>  // cheshire\n#include <tuple>  // cheshire\n"),
    ("template<typename T>\nvoid ImageIntrinsicsTransform(const image::Image<T>& imageIn,\n",
     r"""// cheshire (step 9g): the warp's map - for each output pixel, the source pixel it samples - for a pair of intrinsics and
// a region. Upstream's loop, moved here so that the per-image map and the shared ones come from the same code.
static void cheshireBuildMap(const camera::IntrinsicBase& intrinsicSource,
                             const camera::IntrinsicBase& intrinsicOutput,
                             int widthRoi,
                             int heightRoi,
                             int xOffset,
                             int yOffset,
                             image::Image<Vec2>& map)
{
#pragma omp parallel for
    for (int y = 0; y < heightRoi; ++y)
    {
        for (int x = 0; x < widthRoi; ++x)
        {
            const Vec2 undisto_pix(x + xOffset, y + yOffset);

            // compute coordinates with distortion
            const Vec3 intermediate = intrinsicOutput.backProjectUnit(undisto_pix);
            map(y, x) = intrinsicSource.project(intermediate.homogeneous(), true);
        }
    }
}

// cheshire (step 9g): the maps two views or more share, built before the images and only read while they are exported
struct CheshireMapKey
{
    const camera::IntrinsicBase* source;
    const camera::IntrinsicBase* output;
    int width, height, x, y;
    bool operator<(const CheshireMapKey& o) const
    {
        return std::tie(source, output, width, height, x, y) < std::tie(o.source, o.output, o.width, o.height, o.x, o.y);
    }
};
static std::map<CheshireMapKey, std::shared_ptr<const image::Image<Vec2>>> cheshireMaps;

template<typename T>
void ImageIntrinsicsTransform(const image::Image<T>& imageIn,
"""),
    ("    image::Image<Vec2> map(widthRoi, heightRoi);\n\n#pragma omp parallel for\n    for (int y = 0; y < heightRoi; ++y)\n    {\n"
     "        for (int x = 0; x < widthRoi; ++x)\n        {\n            const Vec2 undisto_pix(x + xOffset, y + yOffset);\n\n"
     "            // compute coordinates with distortion\n"
     "            const Vec3 intermediate = intrinsicOutput.backProjectUnit(undisto_pix);\n"
     "            map(y, x) = intrinsicSource.project(intermediate.homogeneous(), true);\n        }\n    }\n\n"
     "    remapInter(imageIn, map, fillcolor, image_ud);\n}\n",
     r"""    // cheshire (step 9g): the map built before the images when other views share it, else here, by the same function
    const auto cheshireIt = cheshireMaps.find(CheshireMapKey{&intrinsicSource, &intrinsicOutput, widthRoi, heightRoi, xOffset, yOffset});
    if (cheshireIt != cheshireMaps.end())
    {
        remapInter(imageIn, *cheshireIt->second, fillcolor, image_ud);
        return;
    }
    image::Image<Vec2> map(widthRoi, heightRoi);
    cheshireBuildMap(intrinsicSource, intrinsicOutput, widthRoi, heightRoi, xOffset, yOffset, map);

    remapInter(imageIn, map, fillcolor, image_ud);
}
"""),
    ("/**\n * @Brief process a set of images such that they appear captured by a new virtual intrinsic\n",
     r"""/**
 * cheshire (step 9g): the warp maps of the camera pairs two views or more of the range share, most shared first, while
 * CHESHIRE_EXPORT_MAP_CACHE_MB (2048) lasts; 0 builds one per image as upstream does. Each with the region the image's
 * ImageIntrinsicsTransform will ask for, and only for pairs that take the full transform.
 */
static void cheshirePrebuildMaps(const sfmData::SfMData& input, const sfmData::SfMData& target, size_t rangeStart,
                                 size_t rangeEnd, bool exportFullRod)
{
    const long long budgetMb = ::cheshire::env::integer("CHESHIRE_EXPORT_MAP_CACHE_MB", 2048);
    if (budgetMb <= 0)
        return;
    std::map<std::pair<const camera::IntrinsicBase*, const camera::IntrinsicBase*>, int> uses;
    size_t pos = 0;
    for (const auto& item : input.getViews())
    {
        const size_t posImage = pos++;
        if (posImage < rangeStart || posImage >= rangeEnd)
            continue;
        const IndexT intrinsicId = item.second->getIntrinsicId();
        if (input.getIntrinsics().count(intrinsicId) == 0 || target.getIntrinsics().count(intrinsicId) == 0)
            continue;
        ++uses[{&input.getIntrinsic(intrinsicId), &target.getIntrinsic(intrinsicId)}];
    }
    std::vector<std::pair<int, std::pair<const camera::IntrinsicBase*, const camera::IntrinsicBase*>>> order;
    for (const auto& u : uses)
        if (u.second >= 2)
            order.emplace_back(u.second, u.first);
    std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    long long usedMb = 0;
    for (const auto& o : order)
    {
        const camera::IntrinsicBase& source = *o.second.first;
        const camera::IntrinsicBase& output = *o.second.second;
        if (!isFullComputeNeeded(source, output))
            continue;  // the simplified undistortion builds no map
        // the region processImage hands ImageIntrinsicsTransform: the output's size, or the full region of definition
        int w = output.w(), h = output.h(), x = 0, y = 0;
        if (exportFullRod)
        {
            const oiio::ROI rod = computeRod(source, output);
            if (rod.defined())
            {
                w = rod.width();
                h = rod.height();
                x = rod.xbegin;
                y = rod.ybegin;
            }
        }
        const long long mb = (static_cast<long long>(w) * h * static_cast<long long>(sizeof(Vec2))) >> 20;
        if (usedMb + mb > budgetMb)
            continue;
        auto map = std::make_shared<image::Image<Vec2>>(w, h);
        cheshireBuildMap(source, output, w, h, x, y, *map);
        cheshireMaps[CheshireMapKey{&source, &output, w, h, x, y}] = map;
        usedMb += mb;
    }
    if (!cheshireMaps.empty())
        ALICEVISION_LOG_INFO("cheshire: " << cheshireMaps.size() << " warp map(s) built once for the images that share them, " << usedMb
                             << " MB (CHESHIRE_EXPORT_MAP_CACHE_MB=0 for one per image, as upstream)");
}

/**
 * @Brief process a set of images such that they appear captured by a new virtual intrinsic
"""),
    ("    // cheshire (step 9d): one image per thread on every core",
     "    cheshirePrebuildMaps(input, target, rangeStart, rangeEnd, exportFullRod);  // cheshire (step 9g)\n\n"
     "    // cheshire (step 9d): one image per thread on every core"),
]

# 9h (after 0.3.9): the tracks file parsed straight into plain structs by Boost.JSON's parse_into, without the DOM. The
# numbers come from the same parser (basic_parser, imprecise mode, as the DOM's), so the tracks are the same.
STEP9H_TRACKIO = [
    ("#include <aliceVision/dataio/json.hpp>\n#include <fstream>\n",
     "#include <aliceVision/dataio/json.hpp>\n#include <fstream>\n"
     "#include <aliceVision/system/Logger.hpp>  // cheshire: step 9h\n"
     "#include <boost/describe.hpp>  // cheshire\n#include <boost/json/parse_into.hpp>  // cheshire\n"
     "#include <cstring>  // cheshire\n#include <optional>  // cheshire\n#include <vector>  // cheshire\n"),
    ("bool loadTracks(TracksMap& mapTracks, const std::string& filename)\n{\n",
     r"""// cheshire (step 9h): the tracks file straight into plain structs. Upstream parsed it into Boost.JSON's DOM - an object
// with its key strings for every track and every observation - and converted that. parse_into fills these with the
// numbers the same parser reads (basic_parser in its default, imprecise mode, which the DOM uses too), and the
// conversion below repeats tag_invoke's: TrackItem's scale 1 and depth -1 when absent, the first of two equal keys.
namespace cheshireTracks {
struct Item
{
    std::size_t featureId = 0;
    std::vector<double> coords;
    std::optional<double> scale;
    std::optional<double> depth;
};
BOOST_DESCRIBE_STRUCT(Item, (), (featureId, coords, scale, depth))
struct Entry
{
    std::string descType;
    std::vector<std::pair<std::size_t, Item>> featPerView;
};
BOOST_DESCRIBE_STRUCT(Entry, (), (descType, featPerView))

inline bool on()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_TRACKS_PARSE_INTO", true);
    return v;
}

inline bool check()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_TRACKS_PARSE_INTO_CHECK");
    return v;
}

/// False when the file does not fit the structs (then the DOM's way decides, as upstream)
inline bool load(TracksMap& out, const std::string& text)
{
    std::vector<std::pair<std::size_t, Entry>> entries;
    boost::system::error_code ec;
    boost::json::parse_into(entries, text, ec);
    if (ec)
        return false;
    TracksMap tracks;
    for (auto& [trackId, entry] : entries)
    {
        Track track;
        track.descType = feature::EImageDescriberType_stringToEnum(entry.descType);
        for (auto& [viewId, it] : entry.featPerView)
        {
            if (it.coords.size() < 2)
                return false;
            TrackItem item;
            item.featureId = it.featureId;
            item.coords = Vec2(it.coords[0], it.coords[1]);
            item.scale = it.scale ? *it.scale : 1.0;
            item.depth = it.depth ? *it.depth : -1.0;
            track.featPerView.insert({viewId, item});
        }
        tracks.insert({trackId, std::move(track)});
    }
    out = std::move(tracks);
    return true;
}

inline bool same(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

/// CHESHIRE_TRACKS_PARSE_INTO_CHECK=1: every field of both maps, bit for bit; the count of tracks that differ
inline std::size_t differences(const TracksMap& a, const TracksMap& b)
{
    std::size_t n = a.size() > b.size() ? a.size() - b.size() : b.size() - a.size();
    auto ib = b.begin();
    for (auto ia = a.begin(); ia != a.end() && ib != b.end(); ++ia, ++ib)
    {
        bool d = ia->first != ib->first || ia->second.descType != ib->second.descType ||
                 ia->second.featPerView.size() != ib->second.featPerView.size();
        if (!d)
        {
            auto jb = ib->second.featPerView.begin();
            for (auto ja = ia->second.featPerView.begin(); ja != ia->second.featPerView.end(); ++ja, ++jb)
            {
                const TrackItem& x = ja->second;
                const TrackItem& y = jb->second;
                d |= ja->first != jb->first || x.featureId != y.featureId || !same(x.coords(0), y.coords(0)) ||
                     !same(x.coords(1), y.coords(1)) || !same(x.scale, y.scale) || !same(x.depth, y.depth);
            }
        }
        n += d;
    }
    return n;
}
}  // namespace cheshireTracks

bool loadTracks(TracksMap& mapTracks, const std::string& filename)
{
"""),
    ("    // Parse json\n    boost::json::value jv = boost::json::parse(buffer.str());\n",
     r"""    // cheshire (step 9h): straight into plain structs; anything they cannot hold takes the DOM's way below.
    // CHESHIRE_TRACKS_PARSE_INTO=0 always takes the DOM; CHESHIRE_TRACKS_PARSE_INTO_CHECK=1 takes both and compares.
    const std::string cheshireText = buffer.str();
    if (cheshireTracks::on())
    {
        TracksMap cheshireMap;
        if (cheshireTracks::load(cheshireMap, cheshireText))
        {
            if (cheshireTracks::check())
            {
                const boost::json::value cheshireDom = boost::json::parse(cheshireText);
                const TracksMap cheshireReference(map_value_to<std::size_t, track::Track>(cheshireDom));
                std::size_t observations = 0;
                for (const auto& t : cheshireReference)
                    observations += t.second.featPerView.size();
                ALICEVISION_LOG_INFO("cheshire: tracks file check: " << cheshireTracks::differences(cheshireMap, cheshireReference)
                                     << " of " << cheshireReference.size() << " tracks (" << observations
                                     << " observations) differ between parse_into and the DOM");
            }
            mapTracks = std::move(cheshireMap);
            return true;
        }
    }

    // Parse json
    boost::json::value jv = boost::json::parse(cheshireText);
"""),
]

# 9i (after 0.3.9), first part: ExportImages' per-phase profile, as 5g's CHESHIRE_PDS_PROFILE is PrepareDenseScene's.
STEP9I_PROFILE = [
    ("#include <map>  // cheshire: step 9g\n",
     "#include <map>  // cheshire: step 9g\n#include <atomic>  // cheshire: step 9i\n#include <chrono>  // cheshire\n#include <cstdio>  // cheshire\n"),
    ("static void cheshireExportCompression(image::ImageWriteOptions& o)\n",
     r"""// cheshire (step 9i): CHESHIRE_EXPORT_PROFILE=1 prints the thread-seconds each phase of the exported images took
struct CheshireExportProfile
{
    std::atomic<long long> read{0}, prep{0}, warp{0}, write{0}, views{0};
    ~CheshireExportProfile()
    {
        if (::cheshire::env::flag("CHESHIRE_EXPORT_PROFILE") && views.load())
            std::fprintf(stderr, "[cheshire] ExportImages profile: %lld views; thread-seconds: read %.1f, mask+exposure %.1f, warp %.1f, write %.1f\n",
                         views.load(), read.load() / 1e6, prep.load() / 1e6, warp.load() / 1e6, write.load() / 1e6);
    }
};
static CheshireExportProfile& cheshireExportProfile()
{
    static CheshireExportProfile p;
    return p;
}
static long long cheshireUsSince(std::chrono::steady_clock::time_point& t)
{
    const auto now = std::chrono::steady_clock::now();
    const long long us = std::chrono::duration_cast<std::chrono::microseconds>(now - t).count();
    t = now;
    return us;
}

static void cheshireExportCompression(image::ImageWriteOptions& o)
"""),
    ("    image::ExrDeflateWriteScope cheshireDeflateScope;  // cheshire (step 9d): the EXR below, deflated with libdeflate (8f)\n",
     "    image::ExrDeflateWriteScope cheshireDeflateScope;  // cheshire (step 9d): the EXR below, deflated with libdeflate (8f)\n"
     "    auto cheshireT = std::chrono::steady_clock::now();  // cheshire (step 9i): the profile's clock\n"),
    ("    //Applying optional external mask to image\n",
     "    cheshireExportProfile().read += cheshireUsSince(cheshireT);  // cheshire (step 9i)\n\n    //Applying optional external mask to image\n"),
    ("    oiio::ROI roi, rod;\n",
     "    cheshireExportProfile().prep += cheshireUsSince(cheshireT);  // cheshire (step 9i)\n    oiio::ROI roi, rod;\n"),
    ("    //Write the result\n",
     "    cheshireExportProfile().warp += cheshireUsSince(cheshireT);  // cheshire (step 9i)\n\n    //Write the result\n"),
    ("        writeImage(dstFileName, image_ud, writeOptions, metadata, roi);\n",
     "        writeImage(dstFileName, image_ud, writeOptions, metadata, roi);\n"
     "        cheshireExportProfile().write += cheshireUsSince(cheshireT);  // cheshire (step 9i)\n"
     "        ++cheshireExportProfile().views;\n"),
    ("#include <aliceVision/image/cheshireExr.hpp>  // cheshire: step 9d\n",
     "#include <aliceVision/image/cheshireExr.hpp>  // cheshire: step 9d\n"
     "#include <aliceVision/image/cheshireUndistort.hpp>  // cheshire: step 9i\n#include <cstring>  // cheshire\n#include <type_traits>  // cheshire\n"),
    ("    if (cheshireIt != cheshireMaps.end())\n    {\n        remapInter(imageIn, *cheshireIt->second, fillcolor, image_ud);\n        return;\n    }\n",
     r"""    if (cheshireIt != cheshireMaps.end())
    {
        // cheshire (step 9i): on the device when a remapper is free (CheshireRemap, remapInter's arithmetic to the bit),
        // else remapInter. CHESHIRE_EXPORT_DEVICE_CHECK=1 runs remapInter as well, keeps its pixels and counts the
        // images that came out the same.
        if constexpr (std::is_same_v<T, image::RGBAfColor>)
        {
            const image::Image<Vec2>& cheshireMap = *cheshireIt->second;
            const bool cheshireCheck = image::cheshireRemapInterDeviceCheck();
            image::Image<T> cheshireDevice;
            image::Image<T>& cheshireOut = cheshireCheck ? cheshireDevice : image_ud;
            cheshireOut.resize(cheshireMap.width(), cheshireMap.height(), false);
            const float cheshireFill[4] = {fillcolor(0), fillcolor(1), fillcolor(2), fillcolor(3)};
            if (image::cheshireRemapInterOnDevice(cheshireIt->second.get(), reinterpret_cast<const double*>(cheshireMap.data()),
                                                  cheshireMap.width(), cheshireMap.height(), reinterpret_cast<const float*>(imageIn.data()),
                                                  imageIn.width(), imageIn.height(), cheshireFill, reinterpret_cast<float*>(cheshireOut.data())))
            {
                if (!cheshireCheck)
                    return;
                remapInter(imageIn, cheshireMap, fillcolor, image_ud);
                image::cheshireRemapInterCheckCount(
                  std::memcmp(cheshireDevice.data(), image_ud.data(), sizeof(T) * std::size_t(cheshireMap.width()) * std::size_t(cheshireMap.height())) == 0);
                return;
            }
        }
        remapInter(imageIn, *cheshireIt->second, fillcolor, image_ud);
        return;
    }
"""),
]

# 9j (after 0.3.9): the 5-point solver's nullspace by Householder QR, opt-in (CHESHIRE_QR_NULLSPACE5=1), as docs/17's QR
# for the 7-point solver is (CHESHIRE_QR_NULLSPACE=1): a different basis of the same nullspace, so the same essential
# matrices to rounding, not to the bit.
STEP9J_E5 = [
    ("#include <aliceVision/multiview/epipolarEquation.hpp>\n",
     "#include <aliceVision/multiview/epipolarEquation.hpp>\n#include <Eigen/QR>  // cheshire: step 9j\n#include <cstdio>  // cheshire\n"),
    ("/**\n * @brief Compute the nullspace of the linear constraints given by the matches.\n */\n"
     "Mat fivePointsNullspaceBasis(const Mat2X& x1, const Mat2X& x2)\n",
     r"""// cheshire (step 9j): the nullspace of exactly five correspondences - five independent rows in nine columns - by a
// Householder QR of the transpose: Q's last four columns are orthonormal and orthogonal to every row, a basis of the
// same four-dimensional nullspace as the SVD's, without the iterative SVD of the zero-padded 9x9. The polynomial system
// that follows takes any basis of it, so the essential matrices are the same to rounding but not to the bit: opt-in
// with CHESHIRE_QR_NULLSPACE5=1, as the 7-point solver's QR is with CHESHIRE_QR_NULLSPACE=1 (docs/17). With more than
// five correspondences the SVD fits them in the least-squares sense, which this does not reproduce, so those keep it.
static bool cheshireQrNullspace5()
{
    static const bool on = ::cheshire::env::flag("CHESHIRE_QR_NULLSPACE5");
    static const bool announced = []() {  // once per process, both paths (docs/04 marker rule)
        std::fprintf(stderr, on ? "[cheshire] 5-point nullspace: Householder QR (CHESHIRE_QR_NULLSPACE5=1)\n"
                                : "[cheshire] 5-point nullspace: SVD (default; CHESHIRE_QR_NULLSPACE5=1 for QR)\n");
        return true;
    }();
    (void)announced;
    return on;
}

static Mat cheshireFivePointsNullspaceQr(const Eigen::Matrix<double, 9, 9>& A)
{
    const Eigen::Matrix<double, 9, 5> At = A.topRows<5>().transpose();
    const Eigen::HouseholderQR<Eigen::Matrix<double, 9, 5>> qr(At);
    const Eigen::Matrix<double, 9, 9> Q = qr.householderQ();
    return Q.rightCols<4>();
}

/**
 * @brief Compute the nullspace of the linear constraints given by the matches.
 */
Mat fivePointsNullspaceBasis(const Mat2X& x1, const Mat2X& x2)
"""),
    ("    encodeEpipolarEquation(x1, x2, &A);\n    Eigen::JacobiSVD<Eigen::Matrix<double, 9, 9>> svd(A, Eigen::ComputeFullV);\n",
     "    encodeEpipolarEquation(x1, x2, &A);\n"
     "    if (x1.cols() == 5 && cheshireQrNullspace5())  // cheshire (step 9j)\n"
     "        return cheshireFivePointsNullspaceQr(A);\n"
     "    Eigen::JacobiSVD<Eigen::Matrix<double, 9, 9>> svd(A, Eigen::ComputeFullV);\n"),
    ("    encodeEpipolarSphericalEquation(x1, x2, &A);\n    Eigen::JacobiSVD<Eigen::Matrix<double, 9, 9>> svd(A, Eigen::ComputeFullV);\n",
     "    encodeEpipolarSphericalEquation(x1, x2, &A);\n"
     "    if (x1.cols() == 5 && cheshireQrNullspace5())  // cheshire (step 9j)\n"
     "        return cheshireFivePointsNullspaceQr(A);\n"
     "    Eigen::JacobiSVD<Eigen::Matrix<double, 9, 9>> svd(A, Eigen::ComputeFullV);\n"),
]

# 9k (after 0.3.9): 9h's tracks parse says which way the file went, once per process and path (the marker rule of
# docs/04: a port that is silent on success cannot be told from one that never ran). The new SfM nodes that read the
# tracks file - RelativePoseEstimating, SfMBootStrapping, SfMExpanding, IntrinsicsTransforming - carry it, so the
# end-to-end gate can ask for it once they are paired.
STEP9K_TRACKIO = [
    ("            mapTracks = std::move(cheshireMap);\n            return true;\n",
     "            static const bool cheshireSaid = []() {  // cheshire (step 9k): once per process\n"
     "                ALICEVISION_LOG_INFO(\"cheshire: tracks file parsed straight into structs \"\n"
     "                                     \"(CHESHIRE_TRACKS_PARSE_INTO=0 for Boost.JSON's DOM, CHESHIRE_TRACKS_PARSE_INTO_CHECK=1 to compare)\");\n"
     "                return true;\n"
     "            }();\n"
     "            (void)cheshireSaid;\n"
     "            mapTracks = std::move(cheshireMap);\n            return true;\n"),
    ("    boost::json::value jv = boost::json::parse(cheshireText);\n"
     "    mapTracks = track::TracksMap(map_value_to<std::size_t, track::Track>(jv));\n",
     "    boost::json::value jv = boost::json::parse(cheshireText);\n"
     "    mapTracks = track::TracksMap(map_value_to<std::size_t, track::Track>(jv));\n"
     "    static const bool cheshireSaidDom = []() {  // cheshire (step 9k): once per process\n"
     "        if (cheshireTracks::on()) {  // braces: the logging macro is a for statement\n"
     "            ALICEVISION_LOG_INFO(\"cheshire: tracks file read through Boost.JSON's DOM: the structs could not hold it\");\n"
     "        } else {\n"
     "            ALICEVISION_LOG_INFO(\"cheshire: tracks file read through Boost.JSON's DOM (CHESHIRE_TRACKS_PARSE_INTO=0)\");\n"
     "        }\n"
     "        return true;\n"
     "    }();\n"
     "    (void)cheshireSaidDom;\n"),
]

# 9l (after 0.3.9): SfMBootStrapping as Meshroom 2025.1 runs it. Upstream added a required --method (classic, mesh,
# mesh_single, depth) after the AliceVision that 2025.1 ships, whose node never passes it, so the paired node stopped at
# "the option '--method' is required but missing". 2025.1's own binary has no such option: it bootstraps from the pairs
# by epipolar geometry, or with the mesh when --meshFilename names one. Absent, the method is now inferred the same way
# and said so; a Meshroom that passes it (the nightly sends --method "classic") is unaffected.
STEP9L_BOOTSTRAP = [
    ("    (\"method\", po::value<std::string>(&methodString)->required(), \"Bootstrapping method: classic (epipolar geometry), mesh (3D mesh constraints), or depth (depth map information).\")\n",
     ""),
    ("    (\"pairs\", po::value<std::string>(&pairsDirectory)->default_value(pairsDirectory), \"Path to the pairs directory.\")\n",
     "    (\"method\", po::value<std::string>(&methodString)->default_value(methodString), \"Bootstrapping method: classic (epipolar geometry), mesh (3D mesh constraints), or depth (depth map information). \"\n"
     "     \"cheshire (step 9l): when absent - a Meshroom whose node predates the option, 2025.1's - mesh if --meshFilename names one, else classic, as that Meshroom's own binary bootstraps.\")\n"
     "    (\"pairs\", po::value<std::string>(&pairsDirectory)->default_value(pairsDirectory), \"Path to the pairs directory.\")\n"),
    ("    EBOOTSTRAPMETHOD method = EBOOTSTRAPMETHOD_stringToEnum(methodString);\n",
     "    if (methodString.empty())  // cheshire (step 9l)\n"
     "    {\n"
     "        methodString = meshFilename.empty() ? \"classic\" : \"mesh\";\n"
     "        ALICEVISION_LOG_INFO(\"cheshire: no --method given (a Meshroom whose node predates it): \" << methodString\n"
     "                             << \", as that Meshroom's own binary bootstraps\");\n"
     "    }\n"
     "    EBOOTSTRAPMETHOD method = EBOOTSTRAPMETHOD_stringToEnum(methodString);\n"),
]

# 10a: robustModelEstimation's loop body becomes robustModelEstimationOne, which FeatureMatching's overlap calls too
STEP10A_GEOMETRIC = [
    ("using namespace aliceVision::matching;\n\n",
     r"""using namespace aliceVision::matching;

/**
 * cheshire (step 10a): one pair of robustModelEstimation's loop below - the loop's body, moved here unchanged so that
 * FeatureMatching's overlap of the GPU search with this filter (matching/gpu/featureMatchingOverlap.hpp) runs the very
 * same steps. True, with out_inliers, when the pair keeps a model.
 */
template<typename GeometryFunctor>
bool robustModelEstimationOne(MatchesPerDescType& out_inliers,
                              const sfmData::SfMData& sfmData,
                              const feature::RegionsPerView& regionsPerView,
                              const GeometryFunctor& functor,
                              const Pair& imagePair,
                              const MatchesPerDescType& putativeMatchesPerType,
                              std::mt19937& randomNumberGenerator,
                              const bool guidedMatching,
                              const double distanceRatio)
{
    MatchesPerDescType inliers;
    GeometryFunctor geometricFilter = functor;  // use a copy since we are in a multi-thread context
    const EstimationStatus state =
      geometricFilter.geometricEstimation(sfmData, regionsPerView, imagePair, putativeMatchesPerType, randomNumberGenerator, inliers);
    if (!state.hasStrongSupport)
        return false;
    if (guidedMatching)
    {
        MatchesPerDescType guidedGeometricInliers;
        geometricFilter.Geometry_guided_matching(sfmData, regionsPerView, imagePair, distanceRatio, guidedGeometricInliers);
        std::swap(inliers, guidedGeometricInliers);
    }
    out_inliers = std::move(inliers);
    return true;
}

"""),
    (r"""            MatchesPerDescType inliers;
            GeometryFunctor geometricFilter = functor;  // use a copy since we are in a multi-thread context
            const EstimationStatus state =
              geometricFilter.geometricEstimation(sfmData, regionsPerView, imagePair, putativeMatchesPerType, randomNumberGenerator, inliers);
            if (state.hasStrongSupport)
            {
                if (guidedMatching)
                {
                    MatchesPerDescType guidedGeometricInliers;
                    geometricFilter.Geometry_guided_matching(sfmData, regionsPerView, imagePair, distanceRatio, guidedGeometricInliers);
                    std::swap(inliers, guidedGeometricInliers);
                }

#pragma omp critical
""",
     r"""            MatchesPerDescType inliers;
            if (robustModelEstimationOne(inliers, sfmData, regionsPerView, functor, imagePair, putativeMatchesPerType, randomNumberGenerator,
                                         guidedMatching, distanceRatio))  // cheshire (step 10a): the body, shared with FeatureMatching's overlap
            {
#pragma omp critical
"""),
]

# 10a: the GPU matcher's test, beside the function that applies it
STEP10A_REGIONS = [
    ("std::unique_ptr<IRegionsMatcher> createRegionsMatcher(std::mt19937& randomNumberGenerator,\n",
     r"""// cheshire (step 10a): true when createRegionsMatcher below takes the GPU matcher for these regions - the test of its
// GPU blocks. That matcher's Build never reads the generator, which FeatureMatching's overlap of the search with the
// geometric filter relies on (matching/gpu/featureMatchingOverlap.hpp).
bool cheshireGpuSearches(const feature::Regions& regions, matching::EMatcherType matcherType)
{
#ifdef ALICEVISION_HAVE_GPU_MATCHER
    if (!regions.IsScalar() || (matcherType != ANN_L2 && matcherType != BRUTE_FORCE_L2))
        return false;
    if (regions.Type_id() != typeid(unsigned char).name() && regions.Type_id() != typeid(float).name())
        return false;
    return gpu::available() && gpu::supportsDim(regions.DescriptorLength());
#else
    (void)regions;
    (void)matcherType;
    return false;
#endif
}

std::unique_ptr<IRegionsMatcher> createRegionsMatcher(std::mt19937& randomNumberGenerator,
"""),
]

# 10a: FeatureMatching takes the overlap when it can, and upstream's two phases otherwise
STEP10A_MAIN = [
    ("#include <aliceVision/matchingImageCollection/GeometricFilterType.hpp>\n",
     "#include <aliceVision/matchingImageCollection/GeometricFilterType.hpp>\n"
     "#include <aliceVision/matching/gpu/featureMatchingOverlap.hpp>  // cheshire: step 10a\n"),
    ("    if (!pairsPoseKnown.empty())\n",
     r"""    // cheshire (step 10a): when the GPU searches every pair, the geometric filter runs on the other cores while it does
    // (matching/gpu/featureMatchingOverlap.hpp): the same matches; CHESHIRE_FM_OVERLAP=0 for one after the other
    PairwiseMatches cheshireGeometricMatches;
    const bool cheshireOverlapped =
      pairsPoseKnown.empty() && !pairsPoseUnknown.empty() && describerTypes.size() == 1 && !crossMatching &&
      (geometricFilterType == EGeometricFilterType::FUNDAMENTAL_MATRIX || geometricFilterType == EGeometricFilterType::FUNDAMENTAL_WITH_DISTORTION) &&
      matchingImageCollection::cheshireOverlapPossible(regionPerView, pairsPoseUnknown, describerTypes.front(), collectionMatcherType);
    if (cheshireOverlapped)
    {
        ALICEVISION_LOG_INFO("Putative matches (unknown poses): " << pairsPoseUnknown.size() << " image pairs.");
        ALICEVISION_LOG_INFO(EImageDescriberType_enumToString(describerTypes.front()) + " Regions Matching");
        const bool withDistortion = geometricFilterType == EGeometricFilterType::FUNDAMENTAL_WITH_DISTORTION;
        matchingImageCollection::cheshireSearchAndFilter(mapPutativesMatches,
                                                         cheshireGeometricMatches,
                                                         sfmData,
                                                         regionPerView,
                                                         pairsPoseUnknown,
                                                         describerTypes.front(),
                                                         collectionMatcherType,
                                                         distRatio,
                                                         minRequired2DMotion,
                                                         GeometricFilterMatrix_F_AC(geometricErrorMax, maxIteration, geometricEstimator, withDistortion),
                                                         randomNumberGenerator,
                                                         guidedMatching);
    }

    if (!pairsPoseKnown.empty())
"""),
    ("    if (!pairsPoseUnknown.empty())\n",
     "    if (!cheshireOverlapped && !pairsPoseUnknown.empty())  // cheshire (step 10a)\n"),
    ("    filterMatchesByMin2DMotion(mapPutativesMatches, regionPerView, minRequired2DMotion);\n",
     "    if (!cheshireOverlapped)  // cheshire (step 10a): pair by pair in the overlap, above\n"
     "        filterMatchesByMin2DMotion(mapPutativesMatches, regionPerView, minRequired2DMotion);\n"),
    ("    switch (geometricFilterType)\n",
     "    if (cheshireOverlapped)  // cheshire (step 10a): filtered while the GPU searched\n"
     "        geometricMatches = std::move(cheshireGeometricMatches);\n"
     "    else\n"
     "    switch (geometricFilterType)\n"),
]

# 10b: a .desc file in one read when its descriptors are the vector's
STEP10B_DESC = [
    ("#include <vector>\n#include <exception>\n",
     "#include <vector>\n#include <exception>\n#include <type_traits>  // cheshire: step 10b\n"),
    (r"""    constexpr std::size_t oneDescSize = FileDescriptorT::static_size * sizeof(typename FileDescriptorT::bin_type);

    FileDescriptorT fileDescriptor;
""", r"""    constexpr std::size_t oneDescSize = FileDescriptorT::static_size * sizeof(typename FileDescriptorT::bin_type);

    // cheshire (step 10b): when the file's descriptors are the vector's - the same type, nothing in it but the bins -
    // they are read in one call, not one read and one copy per descriptor (23 000 per view on the False Door): the same
    // bytes land in the same places. CHESHIRE_DESC_READ=0 restores upstream's loop.
    if constexpr (std::is_same<DescriptorT, FileDescriptorT>::value && sizeof(DescriptorT) == oneDescSize &&
                  std::is_trivially_copyable<DescriptorT>::value)
    {
        if (::cheshire::env::flag("CHESHIRE_DESC_READ", true))
        {
            const std::size_t count = vec_desc.size() - previousSize;
            if (count != 0)
                fileIn.read(reinterpret_cast<char*>(vec_desc.data() + previousSize), static_cast<std::streamsize>(count * oneDescSize));
            if (fileIn.bad())
                throw std::runtime_error("Can't load descriptor binary file, '" + sfileNameDescs + "' is incorrect !");
            fileIn.close();
            return;
        }
    }

    FileDescriptorT fileDescriptor;
"""),
]

# 10b: the regions of a view set loaded on every core
STEP10B_REGIONS = [
    ("#include <aliceVision/utils/filesIO.hpp>\n",
     "#include <aliceVision/utils/filesIO.hpp>\n#include <aliceVision/alicevision_omp.hpp>  // cheshire: step 10b\n"),
    ("#include <atomic>\n",
     "#include <algorithm>  // cheshire: step 10b\n#include <atomic>\n"),
    ("#pragma omp parallel num_threads(3)\n",
     r"""    // cheshire (step 10b): every core. Upstream's three left most of them idle while a FeatureMatching chunk of the
    // False Door loaded its 2.6 GB of regions - 2 s of a 4 s chunk. A view's regions load on their own and land in the
    // map under its id, so the thread count changes nothing loaded. CHESHIRE_REGIONS_THREADS=3 is upstream's.
    const int cheshireThreads = std::max(1, static_cast<int>(::cheshire::env::integer("CHESHIRE_REGIONS_THREADS", omp_get_max_threads())));
#pragma omp parallel num_threads(cheshireThreads)
"""),
]

# 10c: TracksBuilding's binary copy of the tracks file, which the readers take instead of parsing the JSON
STEP10C_TRACKIO = [
    ("#include <cstring>  // cheshire\n",
     "#include <cstring>  // cheshire\n#include <cstdint>  // cheshire: step 10c\n#include <cstdio>  // cheshire\n#include <string>  // cheshire\n"),
    ("}  // namespace cheshireTracks\n",
     r"""
// cheshire (step 10c): TracksBuilding's binary copy of the tracks file, <file>.cheshire. TracksBuilding parses the file
// it has just written as every reader without the copy parses it (9h, else the DOM) and writes the result; a reader
// takes the copy only when it was made from the bytes the file holds now - their count and a 64-bit hash of them, read
// from the file each time - and parses the file otherwise. RelativePoseEstimating parses the file once per chunk: on
// the False Door 769 MB, 7.5 s of each 10 s chunk, 36 times. Little-endian, fixed widths: a header (magic, the file's
// size and hash, the track and observation counts), then per track its id, describer type and observation count, then
// per observation view id, feature id, x, y, scale and depth; a hash of everything before it closes the copy.
// CHESHIRE_TRACKS_SIDECAR=0 neither writes nor reads it; CHESHIRE_TRACKS_SIDECAR_CHECK=1 parses the file too and compares.
inline bool sidecarOn()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_TRACKS_SIDECAR", true);
    return v;
}

inline bool sidecarCheck()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_TRACKS_SIDECAR_CHECK");
    return v;
}

inline std::string sidecarPath(const std::string& file) { return file + ".cheshire"; }

constexpr char sidecarMagic[8] = {'C', 'H', 'T', 'R', 'K', 'S', '0', '1'};

/// A 64-bit hash of a byte range (four lanes of multiply-xorshift, several GB/s): it tells a changed file from the one
/// the copy was made from, and a damaged copy from a whole one - nothing more is asked of it
inline std::uint64_t hash64(const char* p, std::size_t n)
{
    constexpr std::uint64_t k = 0x9E3779B97F4A7C15ull;
    std::uint64_t h[4] = {std::uint64_t(n), k, ~std::uint64_t(n), k ^ std::uint64_t(n)};
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32)
        for (int l = 0; l < 4; ++l)
        {
            std::uint64_t w;
            std::memcpy(&w, p + i + 8 * l, 8);
            h[l] = (h[l] ^ w) * k;
            h[l] ^= h[l] >> 29;
        }
    for (; i < n; ++i)
        h[0] = (h[0] ^ static_cast<unsigned char>(p[i])) * k;
    std::uint64_t r = h[0] ^ (h[1] * 3) ^ (h[2] * 5) ^ (h[3] * 7);
    r ^= r >> 31;
    r *= k;
    r ^= r >> 29;
    return r;
}

/// The whole file, as bytes, in one read
inline bool readFile(const std::string& path, std::string& out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open())
        return false;
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n < 0)
        return false;
    f.seekg(0, std::ios::beg);
    out.assign(static_cast<std::size_t>(n), '\0');
    return n == 0 || static_cast<bool>(f.read(&out[0], n));
}

inline void put(std::string& b, std::uint64_t v)
{
    char c[8];
    std::memcpy(c, &v, 8);
    b.append(c, 8);
}

inline void put(std::string& b, double v)
{
    char c[8];
    std::memcpy(c, &v, 8);
    b.append(c, 8);
}

inline bool writeSidecar(const TracksMap& tracks, const std::string& file, std::uint64_t fileSize, std::uint64_t fileHash, std::size_t& observations)
{
    observations = 0;
    for (const auto& t : tracks)
        observations += t.second.featPerView.size();
    std::string b;
    b.reserve(8 + 4 * 8 + tracks.size() * 24 + observations * 48 + 8);
    b.append(sidecarMagic, 8);
    put(b, fileSize);
    put(b, fileHash);
    put(b, std::uint64_t(tracks.size()));
    put(b, std::uint64_t(observations));
    for (const auto& [trackId, track] : tracks)
    {
        put(b, std::uint64_t(trackId));
        put(b, std::uint64_t(static_cast<std::int64_t>(track.descType)));
        put(b, std::uint64_t(track.featPerView.size()));
        for (const auto& [viewId, item] : track.featPerView)
        {
            put(b, std::uint64_t(viewId));
            put(b, std::uint64_t(item.featureId));
            put(b, double(item.coords(0)));
            put(b, double(item.coords(1)));
            put(b, double(item.scale));
            put(b, double(item.depth));
        }
    }
    put(b, hash64(b.data(), b.size()));
    const std::string path = sidecarPath(file), tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out.is_open())
            return false;
        out.write(b.data(), static_cast<std::streamsize>(b.size()));
        out.close();
        if (!out)
        {
            std::remove(tmp.c_str());
            return false;
        }
    }
    std::remove(path.c_str());  // rename replaces nothing on Windows
    if (std::rename(tmp.c_str(), path.c_str()) != 0)
    {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

/// False - and out untouched - unless there is a whole copy made from the bytes the file holds now
inline bool readSidecar(TracksMap& out, const std::string& file, std::size_t& observations)
{
    std::string c;
    if (!readFile(sidecarPath(file), c) || c.size() < 8 + 4 * 8 + 8 || std::memcmp(c.data(), sidecarMagic, 8) != 0)
        return false;
    std::uint64_t stored;
    std::memcpy(&stored, c.data() + c.size() - 8, 8);
    if (hash64(c.data(), c.size() - 8) != stored)
        return false;
    const char* p = c.data() + 8;
    const char* const e = c.data() + c.size() - 8;
    auto u64 = [&](std::uint64_t& v) {
        if (e - p < 8)
            return false;
        std::memcpy(&v, p, 8);
        p += 8;
        return true;
    };
    auto f64 = [&](double& v) {
        if (e - p < 8)
            return false;
        std::memcpy(&v, p, 8);
        p += 8;
        return true;
    };
    std::uint64_t fileSize, fileHash, nTracks, nObservations;
    if (!u64(fileSize) || !u64(fileHash) || !u64(nTracks) || !u64(nObservations))
        return false;
    {
        std::string bytes;
        if (!readFile(file, bytes) || bytes.size() != fileSize || hash64(bytes.data(), bytes.size()) != fileHash)
            return false;
    }
    TracksMap tracks;
    std::uint64_t seen = 0;
    for (std::uint64_t t = 0; t < nTracks; ++t)
    {
        std::uint64_t trackId, descType, n;
        if (!u64(trackId) || !u64(descType) || !u64(n))
            return false;
        Track track;
        track.descType = static_cast<feature::EImageDescriberType>(static_cast<std::int64_t>(descType));
        for (std::uint64_t o = 0; o < n; ++o)
        {
            std::uint64_t viewId, featureId;
            double x, y, scale, depth;
            if (!u64(viewId) || !u64(featureId) || !f64(x) || !f64(y) || !f64(scale) || !f64(depth))
                return false;
            TrackItem item;
            item.featureId = static_cast<std::size_t>(featureId);
            item.coords = Vec2(x, y);
            item.scale = scale;
            item.depth = depth;
            track.featPerView.emplace_hint(track.featPerView.end(), static_cast<std::size_t>(viewId), item);
        }
        seen += n;
        tracks.emplace_hint(tracks.end(), static_cast<std::size_t>(trackId), std::move(track));
    }
    if (p != e || seen != nObservations || tracks.size() != nTracks)
        return false;
    observations = static_cast<std::size_t>(seen);
    out = std::move(tracks);
    return true;
}
}  // namespace cheshireTracks
"""),
    ("bool loadTracks(TracksMap& mapTracks, const std::string& filename)\n{\n    std::ifstream tracksFile(filename);\n",
     r"""static bool cheshireParseTracksFile(TracksMap& mapTracks, const std::string& filename);

bool loadTracks(TracksMap& mapTracks, const std::string& filename)
{
    // cheshire (step 10c): TracksBuilding's binary copy of this very file when there is one, else the file's parse
    if (cheshireTracks::sidecarOn())
    {
        TracksMap cheshireCopy;
        std::size_t cheshireObservations = 0;
        if (cheshireTracks::readSidecar(cheshireCopy, filename, cheshireObservations))
        {
            if (cheshireTracks::sidecarCheck())
            {
                TracksMap cheshireParsed;
                if (cheshireParseTracksFile(cheshireParsed, filename))
                {
                    ALICEVISION_LOG_INFO("cheshire: tracks copy check: " << cheshireTracks::differences(cheshireCopy, cheshireParsed) << " of "
                                         << cheshireParsed.size() << " tracks differ from the parsed file (" << cheshireCopy.size()
                                         << " tracks, " << cheshireObservations << " observations in the copy)");
                }
            }
            static const bool cheshireSaid = []() {  // once per process
                ALICEVISION_LOG_INFO("cheshire: tracks read from TracksBuilding's binary copy of the file, made from the same bytes "
                                     "(CHESHIRE_TRACKS_SIDECAR=0 to parse the JSON, CHESHIRE_TRACKS_SIDECAR_CHECK=1 to compare)");
                return true;
            }();
            (void)cheshireSaid;
            mapTracks = std::move(cheshireCopy);
            return true;
        }
    }
    return cheshireParseTracksFile(mapTracks, filename);
}

/// cheshire (step 10c): the file's own parse - upstream's loadTracks, with 9h's
static bool cheshireParseTracksFile(TracksMap& mapTracks, const std::string& filename)
{
    std::ifstream tracksFile(filename);
"""),
    ("bool saveTracks(const TracksMap& mapTracks, const std::string& filename)\n",
     r"""bool cheshireWriteTracksSidecar(const std::string& filename)
{
    if (!cheshireTracks::sidecarOn())
        return false;
    std::uint64_t size = 0, hash = 0;
    {
        std::string bytes;
        if (!cheshireTracks::readFile(filename, bytes))
            return false;
        size = bytes.size();
        hash = cheshireTracks::hash64(bytes.data(), bytes.size());
    }
    TracksMap tracks;
    if (!cheshireParseTracksFile(tracks, filename))  // as a reader without the copy parses it
        return false;
    std::size_t observations = 0;
    if (!cheshireTracks::writeSidecar(tracks, filename, size, hash, observations))
    {
        ALICEVISION_LOG_WARNING("cheshire: the tracks file's binary copy could not be written; its readers parse the file");
        return false;
    }
    ALICEVISION_LOG_INFO("cheshire: tracks file's binary copy written beside it: " << tracks.size() << " tracks, " << observations
                         << " observations; readers take it when the file's bytes match (CHESHIRE_TRACKS_SIDECAR=0 for none)");
    return true;
}

bool saveTracks(const TracksMap& mapTracks, const std::string& filename)
"""),
]

STEP10C_TRACKIO_HPP = [
    ("bool saveTracks(const TracksMap& mapTracks, const std::string& filename);\n",
     r"""bool saveTracks(const TracksMap& mapTracks, const std::string& filename);

/**
 * cheshire (step 10c): parse the tracks file as loadTracks does without a binary copy, and write that copy beside it
 * (<file>.cheshire) for the readers that come after. False when CHESHIRE_TRACKS_SIDECAR=0 or anything fails; then there
 * is no copy and every reader parses the file.
 */
bool cheshireWriteTracksSidecar(const std::string& filename);
"""),
]

# 10d: SfM's residual statistics and outlier filters - loops over every observation, around every bundle adjustment -
# on every core, with upstream's results
STEP10D_HELPERS = r"""// cheshire (step 10d): the SfM statistics' and filters' loops over every observation on every core. Each ran on one
// thread, twice or three times around every bundle adjustment: on the False Door (884 views, 1.31 M landmarks) they were
// about 340 s of SfMExpanding's 741, the adjustments themselves 62. CHESHIRE_SFM_FILTER_THREADS=1 runs upstream's loops;
// CHESHIRE_SFM_FILTER_CHECK=1 runs both and compares.
static int cheshireFilterThreads()
{
    static const int v = std::max(1, static_cast<int>(::cheshire::env::integer("CHESHIRE_SFM_FILTER_THREADS", omp_get_max_threads())));
    static const bool said = []() {
        if (v > 1)
        {
            ALICEVISION_LOG_INFO("cheshire: SfM residual statistics and outlier filters on " << v
                                 << " threads (CHESHIRE_SFM_FILTER_THREADS=1 for upstream's loops, CHESHIRE_SFM_FILTER_CHECK=1 to compare)");
        }
        return true;
    }();
    (void)said;
    return v;
}

static bool cheshireFilterCheck()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_SFM_FILTER_CHECK");
    return v;
}

/// The landmarks in the map's order, for loops that hand them out by index
static std::vector<const sfmData::Landmark*> cheshireLandmarks(const sfmData::SfMData& sfmData)
{
    std::vector<const sfmData::Landmark*> out;
    out.reserve(sfmData.getLandmarks().size());
    for (const auto& landmark : sfmData.getLandmarks())
        out.push_back(&landmark.second);
    return out;
}

/// CHESHIRE_SFM_FILTER_CHECK's tally, printed when the count of comparisons reaches a power of two
static void cheshireCheckTally(const char* what, bool same)
{
    static std::atomic<long long> runs{0}, differing{0};
    const long long n = ++runs;
    const long long d = same ? differing.load() : ++differing;
    if (!same)
    {
        ALICEVISION_LOG_WARNING("cheshire: SfM filter check: " << what << " differs from upstream's loop");
    }
    if ((n & (n - 1)) == 0)
    {
        ALICEVISION_LOG_INFO("cheshire: SfM filter check: " << n - d << " of " << n << " comparisons identical to upstream's loops");
    }
}
"""

STEP10D_STATS = [
    ("#include <aliceVision/track/TracksBuilder.hpp>\n",
     "#include <aliceVision/track/TracksBuilder.hpp>\n#include <aliceVision/alicevision_omp.hpp>  // cheshire: step 10d\n"
     "#include <aliceVision/system/Logger.hpp>  // cheshire\n#include <algorithm>  // cheshire\n#include <atomic>  // cheshire\n"
     "#include <cstring>  // cheshire\n#include <vector>  // cheshire\n"),
    ("void computeResidualsMeanMedian(const sfmData::SfMData& sfmData,\n",
     STEP10D_HELPERS + r"""
/// computeResidualsMeanMedian's residuals on every core: blocks of landmarks in the map's order, each block's residuals
/// in the loop's order, joined in block order - the loop's very vector, so BoxStats gives the same numbers whatever the
/// values (NaN included). False, and nothing done, on one thread.
static bool cheshireStatsResiduals(const sfmData::SfMData& sfmData, const std::set<IndexT>& specificViews, std::vector<double>& out)
{
    const int threads = cheshireFilterThreads();
    if (threads < 2)
        return false;
    const std::vector<const sfmData::Landmark*> landmarks = cheshireLandmarks(sfmData);
    const int blocks = 4 * threads;
    std::vector<std::vector<double>> parts(blocks);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int b = 0; b < blocks; ++b)
    {
        const std::size_t lo = landmarks.size() * b / blocks, hi = landmarks.size() * (b + 1) / blocks;
        std::vector<double>& part = parts[b];
        for (std::size_t i = lo; i < hi; ++i)
        {
            const sfmData::Landmark& landmark = *landmarks[i];
            for (const auto& obs : landmark.getObservations())
            {
                if (!specificViews.empty() && specificViews.count(obs.first) == 0)
                {
                    continue;
                }

                const sfmData::View& view = sfmData.getView(obs.first);
                const aliceVision::geometry::Pose3 pose = sfmData.getPose(view).getTransform();
                const aliceVision::camera::IntrinsicBase& intrinsic = sfmData.getIntrinsic(view.getIntrinsicId());
                const Vec2 residual = intrinsic.residual(pose, landmark.getX().homogeneous(), obs.second.getCoordinates());
                part.push_back(residual.norm());
            }
        }
    }
    const std::size_t first = out.size();
    for (const std::vector<double>& part : parts)
        out.insert(out.end(), part.begin(), part.end());
    if (cheshireFilterCheck())
    {
        std::vector<double> serial;
        for (const auto& track : sfmData.getLandmarks())
        {
            for (const auto& obs : track.second.getObservations())
            {
                if (!specificViews.empty() && specificViews.count(obs.first) == 0)
                {
                    continue;
                }

                const sfmData::View& view = sfmData.getView(obs.first);
                const aliceVision::geometry::Pose3 pose = sfmData.getPose(view).getTransform();
                const aliceVision::camera::IntrinsicBase& intrinsic = sfmData.getIntrinsic(view.getIntrinsicId());
                const Vec2 residual = intrinsic.residual(pose, track.second.getX().homogeneous(), obs.second.getCoordinates());
                serial.push_back(residual.norm());
            }
        }
        const bool same = serial.size() == out.size() - first &&
                          (serial.empty() || std::memcmp(serial.data(), out.data() + first, serial.size() * sizeof(double)) == 0);
        cheshireCheckTally("the residuals of computeResidualsMeanMedian", same);
    }
    return true;
}

void computeResidualsMeanMedian(const sfmData::SfMData& sfmData,
"""),
    (r"""    vecResiduals.reserve(sfmData.getLandmarks().size());

    for (const auto& track : sfmData.getLandmarks())
    {
        const aliceVision::sfmData::Observations& observations = track.second.getObservations();
        for (const auto& obs : observations)
        {
            if (!specificViews.empty() && specificViews.count(obs.first) == 0)
""", r"""    vecResiduals.reserve(sfmData.getLandmarks().size());

    if (!cheshireStatsResiduals(sfmData, specificViews, vecResiduals))  // cheshire (step 10d): on every core, the same vector
    for (const auto& track : sfmData.getLandmarks())
    {
        const aliceVision::sfmData::Observations& observations = track.second.getObservations();
        for (const auto& obs : observations)
        {
            if (!specificViews.empty() && specificViews.count(obs.first) == 0)
"""),
]

STEP10D_FILTERS = [
    ("#include <iterator>\n",
     "#include <iterator>\n#include <aliceVision/alicevision_omp.hpp>  // cheshire: step 10d\n#include <algorithm>  // cheshire\n"
     "#include <atomic>  // cheshire\n#include <map>  // cheshire\n#include <vector>  // cheshire\n"),
    ("IndexT removeOutliersWithPixelResidualError(sfmData::SfMData& sfmData,\n",
     STEP10D_HELPERS + r"""
/// For each landmark in the map's order, whether removeOutliersWithPixelResidualError's test rejects one of its
/// observations - the test as written there, on every core. Empty on one thread: then the walk tests every landmark.
static std::vector<char> cheshirePixelOutliers(const sfmData::SfMData& sfmData, EFeatureConstraint featureConstraint, const double dThresholdPixel)
{
    std::vector<char> flagged;
    const int threads = cheshireFilterThreads();
    if (threads < 2)
        return flagged;
    const std::vector<const sfmData::Landmark*> landmarks = cheshireLandmarks(sfmData);
    auto rejects = [&](const sfmData::Landmark& landmark) {
        for (const auto& [viewId, observation] : landmark.getObservations())
        {
            const sfmData::View* view = sfmData.getViews().at(viewId).get();
            const geometry::Pose3 pose = sfmData.getPose(*view).getTransform();
            const camera::IntrinsicBase* intrinsic = sfmData.getIntrinsics().at(view->getIntrinsicId()).get();

            Vec2 residual = intrinsic->residual(pose, landmark.getX().homogeneous(), observation.getCoordinates());
            if (featureConstraint == EFeatureConstraint::SCALE && observation.getScale() > 0.0)
            {
                // Apply the scale of the feature to get a residual value
                // relative to the feature precision.
                residual /= observation.getScale();
            }

            if ((pose.depth(landmark.getX()) < 0) || (residual.norm() > dThresholdPixel))
                return true;
        }
        return false;
    };
    flagged.assign(landmarks.size(), 0);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1024)
    for (int i = 0; i < static_cast<int>(landmarks.size()); ++i)
        flagged[i] = rejects(*landmarks[i]) ? 1 : 0;
    if (cheshireFilterCheck())
    {
        bool same = true;
        for (std::size_t i = 0; i < landmarks.size(); ++i)
            same = same && (flagged[i] != 0) == rejects(*landmarks[i]);
        cheshireCheckTally("the landmarks removeOutliersWithPixelResidualError tests", same);
    }
    return flagged;
}

/// eraseUnstablePoses' count of each pose's observations on every core: one map per block of landmarks, added up. The
/// same integers; false, and nothing done, on one thread.
static bool cheshirePoseCounts(const sfmData::SfMData& sfmData, std::map<IndexT, IndexT>& posesCount)
{
    const int threads = cheshireFilterThreads();
    if (threads < 2)
        return false;
    std::map<IndexT, IndexT> serial;
    if (cheshireFilterCheck())
        serial = posesCount;
    const std::vector<const sfmData::Landmark*> landmarks = cheshireLandmarks(sfmData);
    const int blocks = 4 * threads;
    std::vector<std::map<IndexT, IndexT>> parts(blocks);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int b = 0; b < blocks; ++b)
    {
        const std::size_t lo = landmarks.size() * b / blocks, hi = landmarks.size() * (b + 1) / blocks;
        std::map<IndexT, IndexT>& part = parts[b];
        for (std::size_t i = lo; i < hi; ++i)
        {
            for (const auto& [viewId, obs] : landmarks[i]->getObservations())
            {
                const IndexT poseId = sfmData.getView(viewId).getPoseId();
                if (posesCount.count(poseId) != 0)
                    ++part[poseId];
            }
        }
    }
    for (const std::map<IndexT, IndexT>& part : parts)
        for (const auto& [poseId, n] : part)
            posesCount[poseId] += n;
    if (cheshireFilterCheck())
    {
        for (const auto& [idLandmark, landmark] : sfmData.getLandmarks())
        {
            for (const auto& [viewId, obs] : landmark.getObservations())
            {
                const auto it = serial.find(sfmData.getView(viewId).getPoseId());
                if (it != serial.end())
                    it->second++;
            }
        }
        cheshireCheckTally("eraseUnstablePoses' counts", serial == posesCount);
    }
    return true;
}

IndexT removeOutliersWithPixelResidualError(sfmData::SfMData& sfmData,
"""),
    (r"""    IndexT outlierCount = 0;
    sfmData::Landmarks::iterator iterTracks = sfmData.getLandmarks().begin();

    while (iterTracks != sfmData.getLandmarks().end())
    {
        sfmData::Observations& observations = iterTracks->second.getObservations();
        sfmData::Observations::iterator itObs = observations.begin();

        while (itObs != observations.end())
""", r"""    IndexT outlierCount = 0;
    sfmData::Landmarks::iterator iterTracks = sfmData.getLandmarks().begin();

    // cheshire (step 10d): which landmarks have an observation the test below rejects, decided on every core by the same
    // test; the walk then tests and erases on those alone, in the same order, and only checks the others' lengths -
    // all it did to them, since their every observation passes
    const std::vector<char> cheshireFlagged = cheshirePixelOutliers(sfmData, featureConstraint, dThresholdPixel);
    std::size_t cheshireIndex = 0;

    while (iterTracks != sfmData.getLandmarks().end())
    {
        sfmData::Observations& observations = iterTracks->second.getObservations();
        sfmData::Observations::iterator itObs = observations.begin();

        if (cheshireFlagged.empty() || cheshireFlagged[cheshireIndex++] != 0)  // cheshire (step 10d)
        while (itObs != observations.end())
"""),
    ("    // Count occurrence of the poses in the Landmark observations\n    for (const auto & [idLandmark, landmark] : landmarks)\n",
     "    // Count occurrence of the poses in the Landmark observations\n"
     "    if (!cheshirePoseCounts(sfmData, posesCount))  // cheshire (step 10d): on every core, the same counts\n"
     "    for (const auto & [idLandmark, landmark] : landmarks)\n"),
]

# 10e: a depth map camera's T cameras from its own landmarks; 10f: the images folder listed once
STEP10E_MVP_HPP = [
    ("namespace sfmData {\nclass SfMData;\n}  // namespace sfmData\n",
     "namespace sfmData {\nclass SfMData;\nclass Landmark;  // cheshire: step 10e\n}  // namespace sfmData\n"),
    ("    std::vector<int> findTileNearestCams(int rc, int nbNearestCams, const std::vector<int>& tCams, const ROI& roi) const;\n",
     r"""    std::vector<int> findTileNearestCams(int rc, int nbNearestCams, const std::vector<int>& tCams, const ROI& roi) const;

    /// cheshire (step 10e): the landmarks each camera observes, by camera index, in the landmark map's order
    using CheshireLandmarksPerCamera = std::vector<std::vector<const sfmData::Landmark*>>;
    CheshireLandmarksPerCamera cheshireLandmarksPerCamera() const;

    /// cheshire (step 10e): the two above, walking only rc's own landmarks from cheshireLandmarksPerCamera() - every
    /// other landmark fails their loops' first test - in the map's order: the same cameras. nullptr: upstream's walk.
    StaticVector<int> findNearestCamsFromLandmarks(int rc, int nbNearestCams, const CheshireLandmarksPerCamera* perCamera) const;
    std::vector<int> findTileNearestCams(int rc, int nbNearestCams, const std::vector<int>& tCams, const ROI& roi,
                                         const CheshireLandmarksPerCamera* perCamera) const;
"""),
]

STEP10E_MVP = [
    ("namespace fs = std::filesystem;\n\nMultiViewParams::MultiViewParams(",
     r"""namespace fs = std::filesystem;

// cheshire (step 10f): CHESHIRE_IMAGES_FOLDER_INDEX=0 searches the images folder once per view, as upstream
static bool cheshireFolderIndex()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_IMAGES_FOLDER_INDEX", true);
    return v;
}

MultiViewParams::MultiViewParams("""),
    ("        std::set<std::pair<int, int>> dimensions;  // for print only\n        int i = 0;\n",
     "        std::set<std::pair<int, int>> dimensions;  // for print only\n        int i = 0;\n"
     "        std::map<fs::path, std::vector<fs::path>> cheshireFilesByStem;  // cheshire (step 10f)\n"
     "        bool cheshireFolderListed = false;\n"),
    (r"""                // find folder file extension
                std::vector<std::string> paths = utils::getFilesPathsFromFolder(_imagesFolder, [&view](const fs::path& path) {
                    return (path.stem() == std::to_string(view.getViewId()) && (image::isSupportedUndistortFormat(path.extension().string())));
                });
""", r"""                // find folder file extension
                // cheshire (step 10f): the folder listed once for all the views - upstream listed it, with a stat of every
                // entry, once per view: 884 x 954 files, about 13 s of every depth map process on the False Door - its
                // regular files grouped by stem in the listing's order; a view takes upstream's test on its stem's files.
                // The same paths.
                std::vector<std::string> paths;
                if (cheshireFolderIndex())
                {
                    if (!cheshireFolderListed)
                    {
                        for (const auto& pathIt : fs::directory_iterator(_imagesFolder))
                        {
                            const fs::path folderPath = pathIt.path();
                            if (is_regular_file(folderPath))
                                cheshireFilesByStem[folderPath.stem()].push_back(folderPath);
                        }
                        cheshireFolderListed = true;
                    }
                    const auto stemFiles = cheshireFilesByStem.find(fs::path(std::to_string(view.getViewId())));
                    if (stemFiles != cheshireFilesByStem.end())
                    {
                        for (const fs::path& path : stemFiles->second)
                        {
                            if (path.stem() == std::to_string(view.getViewId()) && (image::isSupportedUndistortFormat(path.extension().string())))
                                paths.push_back(path.generic_string());
                        }
                    }
                }
                else
                paths = utils::getFilesPathsFromFolder(_imagesFolder, [&view](const fs::path& path) {
                    return (path.stem() == std::to_string(view.getViewId()) && (image::isSupportedUndistortFormat(path.extension().string())));
                });
"""),
    ("StaticVector<int> MultiViewParams::findNearestCamsFromLandmarks(int rc, int nbNearestCams) const\n{\n",
     r"""StaticVector<int> MultiViewParams::findNearestCamsFromLandmarks(int rc, int nbNearestCams) const
{
    return findNearestCamsFromLandmarks(rc, nbNearestCams, nullptr);  // cheshire (step 10e)
}

// cheshire (step 10e): every landmark rc observes, in the landmark map's order - from the caller's per-camera lists when
// it has them, else from the map itself, as upstream walks it (then the visit's first test skips the others)
template<typename F>
static void cheshireForEachLandmarkOf(const sfmData::SfMData& sfmData, const MultiViewParams::CheshireLandmarksPerCamera* perCamera, int rc, F&& visit)
{
    if (perCamera)
    {
        for (const sfmData::Landmark* landmark : (*perCamera)[rc])
            visit(*landmark);
    }
    else
    {
        for (const auto& landmarkPair : sfmData.getLandmarks())
            visit(landmarkPair.second);
    }
}

MultiViewParams::CheshireLandmarksPerCamera MultiViewParams::cheshireLandmarksPerCamera() const
{
    CheshireLandmarksPerCamera out(getNbCameras());
    for (const auto& landmarkPair : _sfmData.getLandmarks())
    {
        for (const auto& observationPair : landmarkPair.second.getObservations())
        {
            const auto camera = _imageIdsPerViewId.find(observationPair.first);
            if (camera != _imageIdsPerViewId.end() && camera->second >= 0 && camera->second < static_cast<int>(out.size()))
                out[camera->second].push_back(&landmarkPair.second);
        }
    }
    return out;
}

StaticVector<int> MultiViewParams::findNearestCamsFromLandmarks(int rc, int nbNearestCams, const CheshireLandmarksPerCamera* perCamera) const
{
"""),
    (r"""    for (const auto& landmarkPair : _sfmData.getLandmarks())
    {
        const auto& observations = landmarkPair.second.getObservations();

        auto viewObsIt = observations.find(viewId);
        if (viewObsIt == observations.end())
            continue;
""", r"""    cheshireForEachLandmarkOf(_sfmData, perCamera, rc, [&](const sfmData::Landmark& cheshireLandmark) {  // cheshire (step 10e)
        const auto& observations = cheshireLandmark.getObservations();

        auto viewObsIt = observations.find(viewId);
        if (viewObsIt == observations.end())
            return;
"""),
    (r"""            const int tc = getIndexFromViewId(otherViewId);
            ++ids.at(tc).value;
        }
    }
""", r"""            const int tc = getIndexFromViewId(otherViewId);
            ++ids.at(tc).value;
        }
    });  // cheshire (step 10e)
"""),
    ("std::vector<int> MultiViewParams::findTileNearestCams(int rc, int nbNearestCams, const std::vector<int>& tCams, const ROI& roi) const\n{\n",
     r"""std::vector<int> MultiViewParams::findTileNearestCams(int rc, int nbNearestCams, const std::vector<int>& tCams, const ROI& roi) const
{
    return findTileNearestCams(rc, nbNearestCams, tCams, roi, nullptr);  // cheshire (step 10e)
}

std::vector<int> MultiViewParams::findTileNearestCams(int rc, int nbNearestCams, const std::vector<int>& tCams, const ROI& roi,
                                                      const CheshireLandmarksPerCamera* perCamera) const
{
"""),
    (r"""    for (const auto& landmarkPair : sfmData.getLandmarks())
    {
        const auto& observations = landmarkPair.second.getObservations();

        auto viewObsIt = observations.find(viewId);

        // has landmark observation for the R camera
        if (viewObsIt == observations.end())
            continue;

        // landmark R camera observation is in the image full-size ROI
        if (!fullsizeRoi.contains(viewObsIt->second.getX(), viewObsIt->second.getY()))
            continue;
""", r"""    cheshireForEachLandmarkOf(sfmData, perCamera, rc, [&](const sfmData::Landmark& cheshireLandmark) {  // cheshire (step 10e)
        const auto& observations = cheshireLandmark.getObservations();

        auto viewObsIt = observations.find(viewId);

        // has landmark observation for the R camera
        if (viewObsIt == observations.end())
            return;

        // landmark R camera observation is in the image full-size ROI
        if (!fullsizeRoi.contains(viewObsIt->second.getX(), viewObsIt->second.getY()))
            return;
"""),
    (r"""            tcScore[tc] += plateauFunction(1, 10, 50, 150, angle);
        }
    }
""", r"""            tcScore[tc] += plateauFunction(1, 10, 50, 150, angle);
        }
    });  // cheshire (step 10e)
"""),
]

STEP10E_DME = [
    ("void DepthMapEstimator::getTilesList(const std::vector<int>& cams, std::vector<Tile>& tiles) const\n",
     r"""// cheshire (step 10e): the T cameras of a depth map camera and of its tiles from that camera's own landmarks, listed once
// per process. Upstream walked all of them for the camera and twice more for each tile: on the False Door (1.31 M
// landmarks) 48 cameras x 8 tiles took about 59 s of every 48-view chunk. The same landmarks in the same order, so the
// same cameras. CHESHIRE_DEPTHMAP_TCAMS_LISTS=0 for upstream's walks, CHESHIRE_DEPTHMAP_TCAMS_CHECK=1 to compare.
static bool cheshireTCamsLists()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_TCAMS_LISTS", true);
    static const bool said = []() {
        if (v)
        {
            ALICEVISION_LOG_INFO("cheshire: depth map T cameras from each camera's own landmarks, listed once "
                                 "(CHESHIRE_DEPTHMAP_TCAMS_LISTS=0 for upstream's walks over every landmark)");
        }
        return true;
    }();
    (void)said;
    return v;
}

void DepthMapEstimator::getTilesList(const std::vector<int>& cams, std::vector<Tile>& tiles) const
"""),
    (r"""    for (int rc : cams)
    {
        // get R camera Tcs list
        const std::vector<int> tCams = _mp.findNearestCamsFromLandmarks(rc, _depthMapParams.maxTCams).getDataWritable();
""", r"""    // cheshire (step 10e): each camera's landmarks listed once
    const mvsUtils::MultiViewParams::CheshireLandmarksPerCamera cheshirePerCamera =
      cheshireTCamsLists() ? _mp.cheshireLandmarksPerCamera() : mvsUtils::MultiViewParams::CheshireLandmarksPerCamera();
    const mvsUtils::MultiViewParams::CheshireLandmarksPerCamera* const cheshireLists = cheshirePerCamera.empty() ? nullptr : &cheshirePerCamera;

    for (int rc : cams)
    {
        // get R camera Tcs list
        const std::vector<int> tCams = _mp.findNearestCamsFromLandmarks(rc, _depthMapParams.maxTCams, cheshireLists).getDataWritable();
"""),
    ("                t.sgmTCams = _mp.findTileNearestCams(rc, _sgmParams.maxTCamsPerTile, tCams, t.roi);\n",
     "                t.sgmTCams = _mp.findTileNearestCams(rc, _sgmParams.maxTCamsPerTile, tCams, t.roi, cheshireLists);  // cheshire (step 10e)\n"),
    ("                    t.refineTCams = _mp.findTileNearestCams(rc, _refineParams.maxTCamsPerTile, tCams, t.roi);\n",
     "                    t.refineTCams = _mp.findTileNearestCams(rc, _refineParams.maxTCamsPerTile, tCams, t.roi, cheshireLists);  // cheshire (step 10e)\n"),
    ("            tiles.push_back(t);\n        }\n    }\n}\n",
     r"""            tiles.push_back(t);
        }
    }

    // cheshire (step 10e): CHESHIRE_DEPTHMAP_TCAMS_CHECK=1 - every tile's T cameras again by upstream's walks
    if (cheshireLists && ::cheshire::env::flag("CHESHIRE_DEPTHMAP_TCAMS_CHECK"))
    {
        std::size_t same = 0;
        for (const Tile& t : tiles)
        {
            const std::vector<int> tCams = _mp.findNearestCamsFromLandmarks(t.rc, _depthMapParams.maxTCams, nullptr).getDataWritable();
            std::vector<int> sgmTCams, refineTCams;
            if (t.roi.isEmpty())
            {
                // no T cameras, as above
            }
            else if (_depthMapParams.chooseTCamsPerTile)
            {
                sgmTCams = _mp.findTileNearestCams(t.rc, _sgmParams.maxTCamsPerTile, tCams, t.roi, nullptr);
                if (_depthMapParams.useRefine)
                    refineTCams = _mp.findTileNearestCams(t.rc, _refineParams.maxTCamsPerTile, tCams, t.roi, nullptr);
            }
            else
            {
                sgmTCams = tCams;
                refineTCams = tCams;
            }
            same += (sgmTCams == t.sgmTCams && refineTCams == t.refineTCams) ? 1 : 0;
        }
        ALICEVISION_LOG_INFO("cheshire: depth map T cameras check: " << same << " of " << tiles.size()
                             << " tiles identical to upstream's walks over every landmark");
    }
}
"""),
]

# 10h: a tile's SGM depth list from its R camera's own landmarks (10e's lists, kept by the estimator)
STEP10H_TILE = [
    ("namespace aliceVision {\nnamespace depthMap {\n",
     "namespace aliceVision {\nnamespace sfmData {\nclass Landmark;  // cheshire: step 10h\n}  // namespace sfmData\n}  // namespace aliceVision\n\n"
     "namespace aliceVision {\nnamespace depthMap {\n"),
    ("    ROI roi;                       //< 2d region of interest of the R image\n",
     "    ROI roi;                       //< 2d region of interest of the R image\n"
     "    const std::vector<const sfmData::Landmark*>* cheshireRcLandmarks = nullptr;  //< cheshire (step 10h): the R camera's landmarks, map order\n"),
]

STEP10H_DME_HPP = [
    ("#include <vector>\n\nnamespace aliceVision {\n",
     "#include <mutex>  // cheshire: step 10h\n#include <vector>\n\nnamespace aliceVision {\n"),
    ("    std::vector<ROI> _tileRoiList;            //< depth maps region-of-interest list\n",
     "    std::vector<ROI> _tileRoiList;            //< depth maps region-of-interest list\n"
     "    mutable mvsUtils::MultiViewParams::CheshireLandmarksPerCamera _cheshirePerCamera;  //< cheshire (step 10h, with 10e): each camera's landmarks\n"
     "    mutable std::once_flag _cheshirePerCameraOnce;  //< cheshire (step 10h): _cheshirePerCamera built once for every GPU's thread\n"),
]

STEP10H_DME = [
    ("#include <algorithm>\n#include <chrono>\n",
     "#include <algorithm>\n#include <atomic>  // cheshire: step 10h\n#include <chrono>\n"),
    ("void DepthMapEstimator::getTilesList(const std::vector<int>& cams, std::vector<Tile>& tiles) const\n",
     r"""// cheshire (step 10h): a tile's SGM depth list from its R camera's own landmarks (the lists 10e keeps), not by walking
// every landmark for the camera and again for each T camera: about 0.4 s of every tile on the False Door, more than the
// tile's GPU work, which waited for it. The same landmarks in the same order, so the same depths.
// CHESHIRE_DEPTHMAP_DEPTHLIST_LISTS=0 for upstream's walks, CHESHIRE_DEPTHMAP_DEPTHLIST_CHECK=1 to compare.
static bool cheshireDepthListLists()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_DEPTHLIST_LISTS", true);
    static const bool said = []() {
        if (v)
        {
            ALICEVISION_LOG_INFO("cheshire: depth map depth lists from each camera's own landmarks "
                                 "(CHESHIRE_DEPTHMAP_DEPTHLIST_LISTS=0 for upstream's walks over every landmark)");
        }
        return true;
    }();
    (void)said;
    return v;
}

static bool cheshireDepthListCheck()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_DEPTHLIST_CHECK");
    return v;
}

/// CHESHIRE_DEPTHMAP_DEPTHLIST_CHECK's tally, printed when the count reaches a power of two
static void cheshireDepthListTally(bool same)
{
    static std::atomic<long long> runs{0}, differing{0};
    const long long n = ++runs;
    const long long d = same ? differing.load() : ++differing;
    if (!same)
    {
        ALICEVISION_LOG_WARNING("cheshire: depth list check: a tile's depth list differs from upstream's walks");
    }
    if ((n & (n - 1)) == 0)
    {
        ALICEVISION_LOG_INFO("cheshire: depth list check: " << n - d << " of " << n << " tiles identical to upstream's walks over every landmark");
    }
}

void DepthMapEstimator::getTilesList(const std::vector<int>& cams, std::vector<Tile>& tiles) const
"""),
    (r"""    // cheshire (step 10e): each camera's landmarks listed once
    const mvsUtils::MultiViewParams::CheshireLandmarksPerCamera cheshirePerCamera =
      cheshireTCamsLists() ? _mp.cheshireLandmarksPerCamera() : mvsUtils::MultiViewParams::CheshireLandmarksPerCamera();
    const mvsUtils::MultiViewParams::CheshireLandmarksPerCamera* const cheshireLists = cheshirePerCamera.empty() ? nullptr : &cheshirePerCamera;
""", r"""    // cheshire (step 10e): each camera's landmarks listed once, kept by the estimator for the tiles' depth lists (10h).
    // Once per estimator: with more than one GPU, computeOnMultiGPUs runs compute(), and so this, on several threads.
    if (cheshireTCamsLists() || cheshireDepthListLists())
        std::call_once(_cheshirePerCameraOnce, [this]() { _cheshirePerCamera = _mp.cheshireLandmarksPerCamera(); });
    const mvsUtils::MultiViewParams::CheshireLandmarksPerCamera* const cheshireAll = _cheshirePerCamera.empty() ? nullptr : &_cheshirePerCamera;
    const mvsUtils::MultiViewParams::CheshireLandmarksPerCamera* const cheshireLists = cheshireTCamsLists() ? cheshireAll : nullptr;
"""),
    ("            t.roi = intersect(_tileRoiList.at(i), rcImageRoi);\n",
     "            t.roi = intersect(_tileRoiList.at(i), rcImageRoi);\n"
     "            t.cheshireRcLandmarks = (cheshireAll && cheshireDepthListLists()) ? &(*cheshireAll)[rc] : nullptr;  // cheshire (step 10h)\n"),
    ("            sgmDepthList.computeListRc();\n",
     r"""            sgmDepthList.computeListRc();

            if (cheshireDepthListCheck() && tile.cheshireRcLandmarks)  // cheshire (step 10h): the same list by upstream's walks
            {
                Tile cheshireRef = tile;
                cheshireRef.cheshireRcLandmarks = nullptr;
                SgmDepthList cheshireRefList(_mp, _sgmParams, cheshireRef);
                cheshireRefList.computeListRc();
                bool same = cheshireRefList.getDepths() == sgmDepthList.getDepths() &&
                            cheshireRefList.getDepthsTcLimits().size() == sgmDepthList.getDepthsTcLimits().size();
                for (std::size_t k = 0; same && k < sgmDepthList.getDepthsTcLimits().size(); ++k)
                    same = cheshireRefList.getDepthsTcLimits()[k].x == sgmDepthList.getDepthsTcLimits()[k].x &&
                           cheshireRefList.getDepthsTcLimits()[k].y == sgmDepthList.getDepthsTcLimits()[k].y;
                cheshireDepthListTally(same);
            }
"""),
]

STEP10H_SGMLIST = [
    ("void SgmDepthList::getMinMaxMidNbDepthFromSfM(float& out_min, float& out_max, float& out_mid, std::size_t& out_nbDepths) const\n",
     r"""// cheshire (step 10h): every landmark the tile's R camera observes, in the landmark map's order - from the per-camera
// list the estimator keeps (10e) when the tile carries it, else from the map itself, as upstream walks it (whose first
// test for the R camera's observation skips the others)
template<typename F>
static void cheshireForEachRcLandmark(const mvsUtils::MultiViewParams& mp, const Tile& tile, F&& visit)
{
    if (tile.cheshireRcLandmarks)
    {
        for (const sfmData::Landmark* landmark : *tile.cheshireRcLandmarks)
            visit(*landmark);
    }
    else
    {
        for (const auto& landmarkPair : mp.getInputSfMData().getLandmarks())
            visit(landmarkPair.second);
    }
}

void SgmDepthList::getMinMaxMidNbDepthFromSfM(float& out_min, float& out_max, float& out_mid, std::size_t& out_nbDepths) const
"""),
    (r"""    // for each landmark
    for (const auto& landmarkPair : _mp.getInputSfMData().getLandmarks())
    {
        const sfmData::Landmark& landmark = landmarkPair.second;
        const Point3d point(landmark.getX()(0), landmark.getX()(1), landmark.getX()(2));

        // find rc observation
        const auto it = landmark.getObservations().find(viewId);

        // no rc observation
        if (it == landmark.getObservations().end())
            continue;
""", r"""    // for each landmark
    cheshireForEachRcLandmark(_mp, _tile, [&](const sfmData::Landmark& landmark) {  // cheshire (step 10h)
        const Point3d point(landmark.getX()(0), landmark.getX()(1), landmark.getX()(2));

        // find rc observation
        const auto it = landmark.getObservations().find(viewId);

        // no rc observation
        if (it == landmark.getObservations().end())
            return;
"""),
    (r"""            midDepthPoint = midDepthPoint + point;
            ++out_nbDepths;
        }
    }
""", r"""            midDepthPoint = midDepthPoint + point;
            ++out_nbDepths;
        }
    });  // cheshire (step 10h)
"""),
    (r"""    // for each landmark
    for (const auto& landmarkPair : _mp.getInputSfMData().getLandmarks())
    {
        const sfmData::Landmark& landmark = landmarkPair.second;
        const Point3d point(landmark.getX()(0), landmark.getX()(1), landmark.getX()(2));

        // no tc observation
        if (landmark.getObservations().find(tcViewId) == landmark.getObservations().end())
            continue;

        // find rc observation
        const auto it = landmark.getObservations().find(rcViewId);

        // no rc observation
        if (it == landmark.getObservations().end())
            continue;
""", r"""    // for each landmark
    cheshireForEachRcLandmark(_mp, _tile, [&](const sfmData::Landmark& landmark) {  // cheshire (step 10h)
        const Point3d point(landmark.getX()(0), landmark.getX()(1), landmark.getX()(2));

        // no tc observation
        if (landmark.getObservations().find(tcViewId) == landmark.getObservations().end())
            return;

        // find rc observation
        const auto it = landmark.getObservations().find(rcViewId);

        // no rc observation
        if (it == landmark.getObservations().end())
            return;
"""),
    (r"""            out_zmin = std::min(out_zmin, depth);
            out_zmax = std::max(out_zmax, depth);
        }
    }
""", r"""            out_zmin = std::min(out_zmin, depth);
            out_zmax = std::max(out_zmax, depth);
        }
    });  // cheshire (step 10h)
"""),
]

# 10i: the new engine's next-best-views ranking a total order (score, then view id), as 5n made the legacy engine's: the
# scores arrive from a parallel loop in the order the threads finish and std::sort left equal scores in that order, so
# which of them made a round's cutoff followed the threads - the False Door's SfMExpanding parted from run to run there
STEP10I_POLICY = [
    ("bool ExpansionPolicyLegacy::process(const sfmData::SfMData & sfmData, const track::TracksHandler & tracksHandler)\n",
     r"""// cheshire (step 10i): the next-best views ranked by score, then by view id, as 5n ranks the legacy engine's. The scores
// arrive from the parallel loop below in the order the threads finish, and std::sort left equal scores in that order, so
// which of them made a round's cutoff followed the threads: two runs of the False Door's SfMExpanding took different
// views into the same round and parted there. CHESHIRE_SFM_VIEW_TIEBREAK=0 for upstream's comparator (score only).
static bool cheshireViewTieBreak()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_SFM_VIEW_TIEBREAK", true);
    static const bool said = []() {
        if (v)
        {
            ALICEVISION_LOG_INFO("cheshire: next-best views ranked by score, then by view id "
                                 "(CHESHIRE_SFM_VIEW_TIEBREAK=0 for upstream's ties in the threads' order)");
        }
        return true;
    }();
    (void)said;
    return v;
}

bool ExpansionPolicyLegacy::process(const sfmData::SfMData & sfmData, const track::TracksHandler & tracksHandler)
"""),
    ("""    //Sort views by decreasing scores
    std::sort(vscoring.begin(), vscoring.end(), 
                [](const ViewScoring & v1, const ViewScoring & v2) 
                {
                    return v1.score > v2.score;
                });
""", """    //Sort views by decreasing scores
    const bool cheshireTieBreak = cheshireViewTieBreak();  // cheshire (step 10i)
    std::sort(vscoring.begin(), vscoring.end(), 
                [cheshireTieBreak](const ViewScoring & v1, const ViewScoring & v2) 
                {
                    if (cheshireTieBreak && v1.score == v2.score)  // cheshire (step 10i): ties by view id
                    {
                        return v1.id < v2.id;
                    }
                    return v1.score > v2.score;
                });
"""),
]

# 10j: a depth map tile's GPU work without a wait for the device on the host. Freeing the fused SGM pass's buffer
# (hipFree, four times a tile) and destroying the colour optimisation's textures (hipDestroyTextureObject) each waited
# for the device, so no tile's host work overlapped the previous tile's kernels. The fused pass now uses the stream's
# own buffer (hip/port/sgm_fused/loop.cu.txt; Sgm's axis accumulator gets the second row it needs), the textures are
# kept per buffer, and the one page-locked buffer refilled per tile waits on an event for its previous copy.
STEP10J_SGM_HPP = [
    ("    cudaStream_t _stream;                                       //< stream for gpu execution\n",
     r"""    cudaStream_t _stream;                                       //< stream for gpu execution

    // cheshire (step 10j): recorded after each copy out of _depths_hmh; the next tile on this stream waits for it
    // before refilling the page-locked buffer, since the host now runs ahead of the device (a copy of an Sgm gets
    // its own event)
    struct CheshireEvent
    {
        cudaEvent_t event = nullptr;
        bool recorded = false;
        CheshireEvent() = default;
        CheshireEvent(const CheshireEvent&) {}
        CheshireEvent& operator=(const CheshireEvent&) { return *this; }
        ~CheshireEvent()
        {
            if (event)
                (void)cudaEventDestroy(event);  // nothing to do about a failure in a destructor
        }
    } _cheshireDepthsCopied;
"""),
]

STEP10J_SGM = [
    ("Sgm::Sgm(const mvsUtils::MultiViewParams& mp,\n",
     r"""// cheshire (step 10j): a depth map tile's GPU work no longer makes the host wait for the device - the fused SGM passes
// keep their column minima in the stream's own buffer and the colour optimisation keeps its textures - so the host
// prepares the next tile (its depth list, its launches) while the device still runs this one. The one page-locked
// buffer refilled per tile waits on an event for its previous copy. CHESHIRE_DEPTHMAP_TILE_OVERLAP=0 for the waits.
static bool cheshireTileOverlap()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_TILE_OVERLAP", true);
    static const bool said = []() {
        if (v)
        {
            ALICEVISION_LOG_INFO("cheshire: depth map tiles overlap: the host prepares the next tile while the device runs "
                                 "this one (CHESHIRE_DEPTHMAP_TILE_OVERLAP=0 for a wait per tile)");
        }
        return true;
    }();
    (void)said;
    return v;
}

Sgm::Sgm(const mvsUtils::MultiViewParams& mp,
"""),
    ("        _volumeAxisAcc_dmp.allocate(CudaSize<2>(maxTileSide, 1));\n",
     "        _volumeAxisAcc_dmp.allocate(CudaSize<2>(maxTileSide, 2));  // cheshire (step 10j): a second row, the fused pass's column minima\n"),
    ("    // copy rc depth data in page-locked host memory\n",
     r"""    // cheshire (step 10j): the previous copy out of this buffer done before it is refilled (the host runs ahead)
    if (cheshireTileOverlap() && _cheshireDepthsCopied.recorded)
        CHECK_CUDA_RETURN_ERROR(cudaEventSynchronize(_cheshireDepthsCopied.event));

    // copy rc depth data in page-locked host memory
"""),
    ("    _depths_dmp.copyFrom(_depths_hmh, _stream);\n",
     r"""    _depths_dmp.copyFrom(_depths_hmh, _stream);
    if (cheshireTileOverlap())  // cheshire (step 10j)
    {
        if (!_cheshireDepthsCopied.event)
            CHECK_CUDA_RETURN_ERROR(cudaEventCreate(&_cheshireDepthsCopied.event));
        CHECK_CUDA_RETURN_ERROR(cudaEventRecord(_cheshireDepthsCopied.event, _stream));
        _cheshireDepthsCopied.recorded = true;
    }
"""),
]

STEP10J_DDSM = [
    ("#include <utility>\n",
     "#include <utility>\n#include <map>  // cheshire: step 10j\n#include <memory>\n#include <mutex>\n#include <tuple>\n"),
    ("__host__ void cuda_depthSimMapOptimizeGradientDescent(",
     r"""// cheshire (step 10j): the colour optimisation's two textures created once per buffer and kept, where each call created
// and destroyed them: HIP's hipDestroyTextureObject waits for the device, so every tile's colour optimisation did. The
// buffers are the Refine's own, one per stream, for the whole estimation. A texture is keyed by device, address, size
// and pitch: a buffer allocated later at the same place with the same shape reads through the same descriptor, one of
// another shape gets its own. The same descriptor over the same memory: the same values.
// CHESHIRE_DEPTHMAP_TILE_OVERLAP=0 for a texture per call.
static bool cheshireKeptTextures()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_TILE_OVERLAP", true);
    return v;
}

static cudaTextureObject_t cheshireKeptTexture(CudaDeviceMemoryPitched<float, 2>& buffer)
{
    static std::mutex m;
    static std::map<std::tuple<int, const void*, size_t, size_t, size_t>, CudaTexture<float, false, false>*> kept;
    int device = 0;
    CHECK_CUDA_RETURN_ERROR(cudaGetDevice(&device));
    const auto key = std::make_tuple(device, static_cast<const void*>(buffer.getBuffer()), buffer.getSize().x(), buffer.getSize().y(),
                                     buffer.getPitch());
    std::lock_guard<std::mutex> lock(m);
    auto it = kept.find(key);
    if (it == kept.end())
        it = kept.emplace(key, new CudaTexture<float, false, false>(buffer)).first;  // never destroyed: that waits for the device
    return it->second->textureObj;
}

__host__ void cuda_depthSimMapOptimizeGradientDescent("""),
    ("""    CudaTexture<float, false, false> imgVarianceTex(inout_imgVariance_dmp); // neighbor interpolation, without normalized coordinates
    CudaTexture<float, false, false> depthTex(inout_tmpOptDepthMap_dmp);    // neighbor interpolation, without normalized coordinates
""", """    // cheshire (step 10j): the kept textures (above), or one per call as upstream with CHESHIRE_DEPTHMAP_TILE_OVERLAP=0
    std::unique_ptr<CudaTexture<float, false, false>> cheshireImgVarianceTex, cheshireDepthTex;
    if (!cheshireKeptTextures())
    {
        cheshireImgVarianceTex.reset(new CudaTexture<float, false, false>(inout_imgVariance_dmp)); // neighbor interpolation, without normalized coordinates
        cheshireDepthTex.reset(new CudaTexture<float, false, false>(inout_tmpOptDepthMap_dmp));    // neighbor interpolation, without normalized coordinates
    }
    const cudaTextureObject_t imgVarianceTexObj = cheshireImgVarianceTex ? cheshireImgVarianceTex->textureObj : cheshireKeptTexture(inout_imgVariance_dmp);
    const cudaTextureObject_t depthTexObj = cheshireDepthTex ? cheshireDepthTex->textureObj : cheshireKeptTexture(inout_tmpOptDepthMap_dmp);
"""),
    ("            imgVarianceTex.textureObj,\n            depthTex.textureObj,\n",
     "            imgVarianceTexObj,  // cheshire (step 10j)\n            depthTexObj,\n"),
]

# 10k: DepthMap's batches overlap. After a batch's tiles the host wrote the batch's maps, then decoded and uploaded the next
# batch's images, the device idle through both: about 1.5 s of every 8 s batch on the False Door. The maps are written on
# their own thread from a second set of the tiles' page-locked results, and the next batch's new images are decoded into
# the image cache while the device runs this batch's tiles (nothing reads that cache in between). MultiViewParams reads the
# images' headers on every core before its per-camera loop (4.4 s of every depth map process at 884 views).
STEP10K_DME = [
    ("#include <atomic>  // cheshire: step 10h\n#include <chrono>\n",
     "#include <atomic>  // cheshire: step 10h\n#include <chrono>\n#include <exception>  // cheshire: step 10k\n#include <future>\n#include <mutex>\n"),
    ("void DepthMapEstimator::getTilesList(const std::vector<int>& cams, std::vector<Tile>& tiles) const\n{\n",
     r"""// cheshire (step 10k): the tiles' T cameras on every core, and a tile's Refine T cameras from its SGM ones when both
// stages ask for as many (getTilesList). CHESHIRE_DEPTHMAP_TILES_PARALLEL=0 for one camera at a time and both calls.
static bool cheshireTilesParallel()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_TILES_PARALLEL", true);
    return v;
}

void DepthMapEstimator::getTilesList(const std::vector<int>& cams, std::vector<Tile>& tiles) const
{
"""),
    (r"""    for (int rc : cams)
    {
        // get R camera Tcs list
        const std::vector<int> tCams = _mp.findNearestCamsFromLandmarks(rc, _depthMapParams.maxTCams, cheshireLists).getDataWritable();
""", r"""    // cheshire (step 10k): the cameras on every core, each camera's tiles in a list of its own and the lists appended in the
    // cameras' order: the same tiles in the same order, since a camera's T cameras depend on that camera alone. A tile's
    // Refine T cameras are its SGM ones when both stages ask for as many: the same call on the same arguments. Upstream
    // ran it camera after camera, 2.0 s of every False Door chunk with the device idle.
    const bool cheshireParallel = cheshireTilesParallel();
    const auto cheshireT0 = std::chrono::steady_clock::now();
    const int cheshireNbCams = static_cast<int>(cams.size());
    std::vector<std::vector<Tile>> cheshireCamTiles(cams.size());
    std::exception_ptr cheshireError;  // the first failure, raised after the loop (an exception may not leave an OpenMP loop)
    std::mutex cheshireErrorMutex;
#pragma omp parallel for schedule(dynamic) if (cheshireParallel)
    for (int cheshireCam = 0; cheshireCam < cheshireNbCams; ++cheshireCam)
    try
    {
        const int rc = cams[cheshireCam];
        std::vector<Tile>& cheshireTiles = cheshireCamTiles[cheshireCam];

        // get R camera Tcs list
        const std::vector<int> tCams = _mp.findNearestCamsFromLandmarks(rc, _depthMapParams.maxTCams, cheshireLists).getDataWritable();
"""),
    (r"""                if (_depthMapParams.useRefine)
                    t.refineTCams = _mp.findTileNearestCams(rc, _refineParams.maxTCamsPerTile, tCams, t.roi, cheshireLists);  // cheshire (step 10e)
""", r"""                if (_depthMapParams.useRefine)
                    t.refineTCams = (cheshireParallel && _refineParams.maxTCamsPerTile == _sgmParams.maxTCamsPerTile)
                                      ? t.sgmTCams  // cheshire (step 10k): the same call
                                      : _mp.findTileNearestCams(rc, _refineParams.maxTCamsPerTile, tCams, t.roi, cheshireLists);  // cheshire (step 10e)
"""),
    (r"""            tiles.push_back(t);
        }
    }

    // cheshire (step 10e): CHESHIRE_DEPTHMAP_TCAMS_CHECK=1 - every tile's T cameras again by upstream's walks
""", r"""            cheshireTiles.push_back(t);
        }
    }
    catch (...)
    {
        std::lock_guard<std::mutex> lock(cheshireErrorMutex);
        if (!cheshireError)
            cheshireError = std::current_exception();
    }
    if (cheshireError)
        std::rethrow_exception(cheshireError);
    for (const std::vector<Tile>& cheshireTiles : cheshireCamTiles)  // cheshire (step 10k): in the cameras' order
        tiles.insert(tiles.end(), cheshireTiles.begin(), cheshireTiles.end());
    ALICEVISION_LOG_INFO("cheshire: depth map tiles' T cameras for " << cams.size() << " cameras in "
                         << std::chrono::duration<double>(std::chrono::steady_clock::now() - cheshireT0).count() << " s"
                         << (cheshireParallel ? " on every core" : " (CHESHIRE_DEPTHMAP_TILES_PARALLEL=0)"));

    // cheshire (step 10e): CHESHIRE_DEPTHMAP_TCAMS_CHECK=1 - every tile's T cameras again by upstream's walks
"""),
    ("void DepthMapEstimator::compute(int cudaDeviceId, const std::vector<int>& cams)\n{\n",
     r"""// cheshire (step 10k): the batches overlap. A batch's depth and similarity maps are written on their own thread while the
// next batch loads and runs, from a second set of the tiles' page-locked results, and the next batch's images that are not
// on the device are decoded into the image cache while the device runs this batch's tiles: nothing reads that cache
// between a batch's upload and the next batch's load, which waits for the decodes and finds the images there. Upstream did
// each in turn with the device idle, about 1.5 s of every 8 s batch on the False Door. The same images, uploaded in the
// same order, and the same files. CHESHIRE_DEPTHMAP_BATCH_OVERLAP=0 for one step after another.
static bool cheshireBatchOverlap()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_BATCH_OVERLAP", true);
    static const bool said = []() {
        if (v)
        {
            ALICEVISION_LOG_INFO("cheshire: depth map batches overlap: a batch's maps are written and the next batch's images "
                                 "decoded while the device runs (CHESHIRE_DEPTHMAP_BATCH_OVERLAP=0 for one step after another)");
        }
        return true;
    }();
    (void)said;
    return v;
}

/// cheshire (step 10k): the cameras' images decoded into the image cache, in parallel as the batch's load decodes them;
/// the first failure is raised after the loop (an exception may not leave an OpenMP loop)
static void cheshireDecodeImages(mvsUtils::ImagesCache<image::Image<image::RGBAfColor>>& ic, const std::vector<int>& cams, int threads)
{
    std::exception_ptr error;
    std::mutex errorMutex;
    const int nbCams = static_cast<int>(cams.size());
#pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int k = 0; k < nbCams; ++k)
    {
        try
        {
            ic.refreshImage_sync(cams[k]);
        }
        catch (...)
        {
            std::lock_guard<std::mutex> lock(errorMutex);
            if (!error)
                error = std::current_exception();
        }
    }
    if (error)
        std::rethrow_exception(error);
}

void DepthMapEstimator::compute(int cudaDeviceId, const std::vector<int>& cams)
{
"""),
    (r"""    // allocate final deth/similarity map tile list in host memory
    std::vector<std::vector<CudaHostMemoryHeap<float2, 2>>> depthSimMapTilePerCam(nbRcPerBatch);
    std::vector<std::vector<std::pair<float, float>>> depthMinMaxTilePerCam(nbRcPerBatch);

    for (int i = 0; i < nbRcPerBatch; ++i)
    {
""", r"""    // cheshire (step 10k): two sets of a batch's tile results when the batches overlap, one written while the next batch
    // fills the other (see cheshireBatchOverlap)
    const int cheshireSets = (cheshireBatchOverlap() && static_cast<int>(tiles.size()) > nbTilesPerBatch) ? 2 : 1;

    // allocate final deth/similarity map tile list in host memory
    std::vector<std::vector<CudaHostMemoryHeap<float2, 2>>> depthSimMapTilePerCam(nbRcPerBatch * cheshireSets);
    std::vector<std::vector<std::pair<float, float>>> depthMinMaxTilePerCam(nbRcPerBatch * cheshireSets);

    for (int i = 0; i < nbRcPerBatch * cheshireSets; ++i)
    {
"""),
    (r"""    // compute each batch of R cameras
    for (int b = 0; b < nbBatches; ++b)
    {
""", r"""    // cheshire (step 10k): a batch's cameras in device-insertion order - R, then its SGM and Refine T cameras, per tile -
    // the list the batch's load walks and the one the previous batch decodes ahead from
    const auto cheshireBatchCams = [&](int batch) {
        std::vector<int> batchCams;
        std::vector<char> seen(_mp.ncams, 0);
        auto add = [&](int cam) {
            if (!seen[cam])
            {
                seen[cam] = 1;
                batchCams.push_back(cam);
            }
        };
        const int first = batch * nbTilesPerBatch;
        const int last = std::min((batch + 1) * nbTilesPerBatch, static_cast<int>(tiles.size()));
        for (int i = first; i < last; ++i)
        {
            const Tile& tile = tiles.at(i);
            add(tile.rc);
            for (const int tc : tile.sgmTCams)
                add(tc);
            if (_depthMapParams.useRefine)
                for (const int tc : tile.refineTCams)
                    add(tc);
        }
        return batchCams;
    };
#if defined(CHESHIRE_HIP)
    // with CheshireEXR (6m) the load decodes on the device, not into the image cache
    const bool cheshireDecodeAhead = cheshireSets > 1 && !(ic.isFullResolution() && cheshireDeviceExrEnabled());
#else
    const bool cheshireDecodeAhead = cheshireSets > 1;
#endif
    const int cheshireHostSlots = std::max(1, ic.getCacheSize());
    const int cheshireDecodeThreads = std::max(1, omp_get_max_threads() - 1);  // one core left to the tiles' host work
    int cheshireDecodedAhead = 0;       // the next batch's images decoded ahead
    std::future<void> cheshireDecodes;  // those decodes, waited for by the next batch's load
    std::future<void> cheshireWrites;   // a batch's maps, waited for before the next batch's are written

    // compute each batch of R cameras
    for (int b = 0; b < nbBatches; ++b)
    {
"""),
    (r"""            std::vector<int> batchCams;  // device-insertion order: R, then its SGM and Refine T cameras, per tile
            {
                std::vector<char> seen(_mp.ncams, 0);
                auto add = [&](int cam) {
                    if (!seen[cam])
                    {
                        seen[cam] = 1;
                        batchCams.push_back(cam);
                    }
                };
                for (int i = firstTileIndex; i < lastTileIndex; ++i)
                {
                    const Tile& tile = tiles.at(i);
                    add(tile.rc);
                    for (const int tc : tile.sgmTCams)
                        add(tc);
                    if (_depthMapParams.useRefine)
                        for (const int tc : tile.refineTCams)
                            add(tc);
                }
            }
            std::vector<int> newCams;
""", r"""            // cheshire (step 10k): the images the previous batch decoded ahead are in the image cache before it is read
            if (cheshireDecodes.valid())
                cheshireDecodes.get();
            const int cheshireAhead = cheshireDecodedAhead;
            cheshireDecodedAhead = 0;
            const std::vector<int> batchCams = cheshireBatchCams(b);  // device-insertion order: R, then its SGM and Refine T cameras, per tile
            std::vector<int> newCams;
"""),
    ("                                                              << \" s\");\n",
     "                                                              << \" s\" << (cheshireAhead > 0 ? \"; \" + std::to_string(cheshireAhead)"
     " + \" of those decoded during the previous batch's tiles\" : std::string()));  // cheshire (step 10k)\n"),
    (r"""        // wait for camera loading in device cache
        cudaDeviceSynchronize();

        // compute each batch tile
        for (int i = firstTileIndex; i < lastTileIndex; ++i)
        {
            Tile& tile = tiles.at(i);
            // cheshire: the slot by position in the batch. Upstream used tile.rc % nbRcPerBatch, which
            // needs the batch's cameras to be consecutive indices; in tour order (5u) they are not,
            // and two cameras of a batch could share a slot.
            const int batchCamIndex = (i / nbTilesPerCamera) % nbRcPerBatch;
""", r"""        // wait for camera loading in device cache
        cudaDeviceSynchronize();

        // cheshire (step 10k): the next batch's images that are not on the device - the start of its load's list, as many
        // as the image cache holds - decoded now, while the device runs this batch's tiles (see cheshireBatchOverlap)
        if (cheshireDecodeAhead && b + 1 < nbBatches)
        {
            std::vector<int> next;
            for (const int cam : cheshireBatchCams(b + 1))
            {
                if (!deviceCache.hasMipmapImage(cam))
                    next.push_back(cam);
            }
            if (static_cast<int>(next.size()) > cheshireHostSlots)
                next.resize(cheshireHostSlots);
            cheshireDecodedAhead = static_cast<int>(next.size());
            if (!next.empty())  // a failure is raised where the next load waits
                cheshireDecodes = std::async(std::launch::async, [&ic, next, cheshireDecodeThreads]() { cheshireDecodeImages(ic, next, cheshireDecodeThreads); });
        }

        // compute each batch tile
        for (int i = firstTileIndex; i < lastTileIndex; ++i)
        {
            Tile& tile = tiles.at(i);
            // cheshire: the slot by position in the batch. Upstream used tile.rc % nbRcPerBatch, which
            // needs the batch's cameras to be consecutive indices; in tour order (5u) they are not,
            // and two cameras of a batch could share a slot.
            const int batchCamIndex = (b % cheshireSets) * nbRcPerBatch + (i / nbTilesPerCamera) % nbRcPerBatch;  // cheshire (step 10k): this batch's set
"""),
    (r"""        // write depth/sim map result
        for (int camPos = firstCamPos; camPos <= lastCamPos; ++camPos)
        {
            const int c = tiles.at(camPos * nbTilesPerCamera).rc;
            const int batchCamIndex = camPos % nbRcPerBatch;

            if (_depthMapParams.useRefine)
                writeDepthSimMapFromTileList(
                  c, _mp, _tileParams, _tileRoiList, depthSimMapTilePerCam.at(batchCamIndex), _refineParams.scale, _refineParams.stepXY);
            else
                writeDepthSimMapFromTileList(
                  c, _mp, _tileParams, _tileRoiList, depthSimMapTilePerCam.at(batchCamIndex), _sgmParams.scale, _sgmParams.stepXY);

            if (_depthMapParams.exportTilePattern)
                exportDepthSimMapTilePatternObj(c, _mp, _tileRoiList, depthMinMaxTilePerCam.at(batchCamIndex));
        }
    }
""", r"""        // write depth/sim map result
        // cheshire (step 10k): from this batch's set, on their own thread when the batches overlap; the previous batch's
        // maps are written first, since the next batch's tiles fill their set
        const int cheshireSet = b % cheshireSets;
        auto cheshireWriteBatch = [&, firstCamPos, lastCamPos, cheshireSet]() {
            for (int camPos = firstCamPos; camPos <= lastCamPos; ++camPos)
            {
                const int c = tiles.at(camPos * nbTilesPerCamera).rc;
                const int batchCamIndex = cheshireSet * nbRcPerBatch + camPos % nbRcPerBatch;

                if (_depthMapParams.useRefine)
                    writeDepthSimMapFromTileList(
                      c, _mp, _tileParams, _tileRoiList, depthSimMapTilePerCam.at(batchCamIndex), _refineParams.scale, _refineParams.stepXY);
                else
                    writeDepthSimMapFromTileList(
                      c, _mp, _tileParams, _tileRoiList, depthSimMapTilePerCam.at(batchCamIndex), _sgmParams.scale, _sgmParams.stepXY);

                if (_depthMapParams.exportTilePattern)
                    exportDepthSimMapTilePatternObj(c, _mp, _tileRoiList, depthMinMaxTilePerCam.at(batchCamIndex));
            }
        };
        if (cheshireWrites.valid())
            cheshireWrites.get();
        if (cheshireSets > 1)
            cheshireWrites = std::async(std::launch::async, cheshireWriteBatch);
        else
            cheshireWriteBatch();
    }

    // cheshire (step 10k): the last batch's maps written
    if (cheshireWrites.valid())
        cheshireWrites.get();
"""),
]

STEP10K_MVP = [
    ("#include <filesystem>\n#include <iostream>\n#include <set>\n",
     "#include <aliceVision/alicevision_omp.hpp>  // cheshire: step 10k\n\n#include <exception>\n#include <filesystem>\n#include <iostream>\n#include <set>\n"),
    (r"""static bool cheshireFolderIndex()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_IMAGES_FOLDER_INDEX", true);
    return v;
}
""", r"""static bool cheshireFolderIndex()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_IMAGES_FOLDER_INDEX", true);
    return v;
}

// cheshire (step 10k): the images' headers read on every core before the loop that uses them - upstream read them one at
// a time in that loop, 4.4 s of every depth map process on the False Door's 884 views (12 s from a cold disk) - and the
// loop run as it was, in camera order, on what was read: the same values, the same logs, an error raised at the camera
// that had it. CHESHIRE_IMAGES_METADATA_PARALLEL=0 for the reads in the loop.
static bool cheshireMetadataParallel()
{
    static const bool v = ::cheshire::env::flag("CHESHIRE_IMAGES_METADATA_PARALLEL", true);
    static const bool said = []() {
        if (v)
        {
            ALICEVISION_LOG_INFO("cheshire: image headers read on every core (CHESHIRE_IMAGES_METADATA_PARALLEL=0 for one at a time)");
        }
        return true;
    }();
    (void)said;
    return v;
}
"""),
    (r"""    for (int i = 0; i < getNbCameras(); ++i)
    {
        const ImageParams& imgParams = _imagesParams.at(i);

        oiio::ParamValueList metadata;
        oiio::ParamValueList::const_iterator scaleIt = metadata.end();
        oiio::ParamValueList::const_iterator pIt = metadata.end();

        const bool fileExists = utils::exists(imgParams.path);
        if (fileExists)
        {
            metadata = image::readImageMetadata(imgParams.path);
""", r"""    // cheshire (step 10k): every camera's header first, on every core (see cheshireMetadataParallel)
    struct CheshireHeader
    {
        bool exists = false;
        oiio::ParamValueList metadata;
        int width = 0;
        int height = 0;
        std::exception_ptr error;  // raised where the loop below reads this camera
    };
    std::vector<CheshireHeader> cheshireHeaders;
    if (cheshireMetadataParallel() && getNbCameras() > 1)
    {
        cheshireHeaders.resize(getNbCameras());
#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < getNbCameras(); ++i)
        {
            CheshireHeader& header = cheshireHeaders[i];
            try
            {
                const std::string& path = _imagesParams.at(i).path;
                header.exists = utils::exists(path);
                if (header.exists)
                {
                    header.metadata = image::readImageMetadata(path);
                    const auto scaleIt = header.metadata.find("AliceVision:downscale");
                    if (!(scaleIt != header.metadata.end() && scaleIt->type() == oiio::TypeDesc::INT))
                        image::readImageSize(path, header.width, header.height);  // the loop's fallback for the scale
                }
            }
            catch (...)
            {
                header.error = std::current_exception();
            }
        }
    }

    for (int i = 0; i < getNbCameras(); ++i)
    {
        const ImageParams& imgParams = _imagesParams.at(i);

        oiio::ParamValueList metadata;
        oiio::ParamValueList::const_iterator scaleIt = metadata.end();
        oiio::ParamValueList::const_iterator pIt = metadata.end();

        CheshireHeader* const cheshireHeader = cheshireHeaders.empty() ? nullptr : &cheshireHeaders[i];  // cheshire (step 10k)
        if (cheshireHeader && cheshireHeader->error)
            std::rethrow_exception(cheshireHeader->error);
        const bool fileExists = cheshireHeader ? cheshireHeader->exists : utils::exists(imgParams.path);
        if (fileExists)
        {
            metadata = cheshireHeader ? std::move(cheshireHeader->metadata) : image::readImageMetadata(imgParams.path);
"""),
    (r"""            // use image dimension
            int w, h;
            image::readImageSize(imgParams.path, w, h);
""", r"""            // use image dimension
            int w, h;
            if (cheshireHeader)  // cheshire (step 10k): read above
            {
                w = cheshireHeader->width;
                h = cheshireHeader->height;
            }
            else
                image::readImageSize(imgParams.path, w, h);
"""),
]

# 10g: the image cache's "oldest" slot by load order, not by clock() - whose millisecond ties evicted read-ahead images
# before their use, so texturing decoded most images twice in most passes
STEP10G_CACHE_HPP = [
    ("    std::mutex _slotMutex;  // cheshire: slot bookkeeping, allows parallel loads of different cameras\n",
     "    std::mutex _slotMutex;  // cheshire: slot bookkeeping, allows parallel loads of different cameras\n"
     "    long _cheshireLoadOrder = 0;  // cheshire (step 10g): the slots' load order, under _slotMutex\n"),
]

STEP10G_CACHE = [
    ("    _mapIdClock.resize(_N_PRELOADED_IMAGES, clock());\n",
     "    _mapIdClock.resize(_N_PRELOADED_IMAGES, cheshireLoadOrderOn() ? 0L : long(clock()));  // cheshire (step 10g): new slots first\n"),
    ("            _mapIdClock[mapId] = clock();\n",
     "            _mapIdClock[mapId] = cheshireLoadOrderOn() ? ++_cheshireLoadOrder : long(clock());  // cheshire (step 10g)\n"),
    ("template<typename Image>\nvoid ImagesCache<Image>::setCacheSize(int nbPreload)\n",
     r"""// cheshire (step 10g): a slot's age is its place in the load order. Upstream stamped it with clock(), which counts
// milliseconds on Windows: the read-ahead fills many slots within one, the oldest is then the lowest slot index among
// the ties, and when the slots' order no longer follows the cameras' - after a pass of texturing left them rotated - a
// read-ahead evicted images not used yet, which were read again. On the False Door's texturing most passes decoded
// every image twice (250 s against 88 s a pass). The same images, read once. CHESHIRE_IMAGES_CACHE_CLOCK=1: clock().
static bool cheshireLoadOrderOn()
{
    static const bool v = !::cheshire::env::flag("CHESHIRE_IMAGES_CACHE_CLOCK");
    return v;
}

template<typename Image>
void ImagesCache<Image>::setCacheSize(int nbPreload)
"""),
]

STEP10C_BUILDING = [
    ("    of << boost::json::serialize(jv);\n    of.close();\n",
     "    of << boost::json::serialize(jv);\n    of.close();\n"
     "    jv.emplace_null();  // cheshire (step 10c): the DOM's memory goes before the copy's parse\n"
     "    track::cheshireWriteTracksSidecar(tracksFilename);  // cheshire (step 10c): the binary copy its readers take\n"),
]

STEP11A_COLOR = [
    ("namespace aliceVision {\nnamespace depthMap {\n\n// color Euclidean distance\n",
     r"""#ifdef CHESHIRE_HIP
// cheshire (step 11a): norm3df's own pieces in the ROCm device libraries (OCML)
extern "C" __device__ float __ocml_len3_f32(float, float, float);
extern "C" __device__ float __ocml_fmuladd_f32(float, float, float);
extern "C" __device__ float __ocml_ldexp_f32(float, int);
#endif

namespace aliceVision {
namespace depthMap {

// cheshire (step 11a): the colour distances without double precision. HIP's norm3df is OCML's __ocml_len3_f32: it sorts
// |x|, |y|, |z| by their bits, takes the largest's frexp exponent e through a double (a conversion and a frexp, so that a
// denormal gets its true exponent), scales the three by 2^-e, sums their squares with two fmuladds, takes the square root
// and scales it back by 2^e. The conversion and the frexp are FP64 instructions, which RDNA runs at a fraction of the
// single-precision rate, and a refine sample measures two colour distances (CostYKfromLab, once per camera).
// cheshireLen3 is the same function with one change: when the largest magnitude is a normal float, its frexp exponent is
// its biased exponent minus 126, read from the bits - the same integer, so the same scaling, sums, root and result. When
// all three are zeros the same steps give +0, the library's result, so zeros - a patch's centre pixel against itself,
// flat image regions - stay on this path; a denormal, infinite or NaN largest magnitude calls __ocml_len3_f32 itself.
// The library's own fmuladd and ldexp, so both lower the same way on every target. hip/tests/len3 compares the two bit
// for bit (17.2 G inputs: colour differences, any bit pattern, denormal and tiny largest magnitudes, zeros among colour
// differences - no difference) and times them (3.4x on an RX 9070). CHESHIRE_DEPTHMAP_LEN3=0 for norm3df
// (cheshireLen3Configure, deviceSimilarityVolume.cu, clears the flag); CUDA builds keep norm3df.
#ifdef CHESHIRE_HIP
__constant__ int cheshireLen3On_d = 1;

__device__ __forceinline__ float cheshireLen3(float x, float y, float z)
{
    const unsigned ua = __float_as_uint(fabsf(x));
    const unsigned ub = __float_as_uint(fabsf(y));
    const unsigned uc = __float_as_uint(fabsf(z));
    const unsigned m1 = max(ua, ub);
    const unsigned n1 = min(ua, ub);
    const unsigned a = max(m1, uc);
    const unsigned n2 = min(m1, uc);
    const unsigned b = max(n1, n2);
    const unsigned c = min(n1, n2);
    const unsigned biased = a >> 23;  // the sign bit is clear
    if ((biased == 0u && a != 0u) || biased == 255u)  // denormal largest magnitude, or inf / NaN: the library's own path
        return __ocml_len3_f32(x, y, z);
    const int e = int(biased) - 126;  // frexp's exponent of a normal float (all zeros: any e gives +0)
    const float as = __ocml_ldexp_f32(__uint_as_float(a), -e);
    const float bs = __ocml_ldexp_f32(__uint_as_float(b), -e);
    const float cs = __ocml_ldexp_f32(__uint_as_float(c), -e);
    const float t = __ocml_fmuladd_f32(as, as, __ocml_fmuladd_f32(bs, bs, cs * cs));
    return __ocml_ldexp_f32(__builtin_amdgcn_sqrtf(t), e);
}

__device__ __forceinline__ float cheshireNorm3(float x, float y, float z)
{
    return cheshireLen3On_d ? cheshireLen3(x, y, z) : norm3df(x, y, z);
}
#else
__device__ __forceinline__ float cheshireNorm3(float x, float y, float z) { return norm3df(x, y, z); }
#endif

// color Euclidean distance
"""),
    ("__device__ inline float euclideanDist3(const float3 x1, const float3 x2)\n{\n"
     "    // return sqrtf((x1.x - x2.x) * (x1.x - x2.x) + (x1.y - x2.y) * (x1.y - x2.y) + (x1.z - x2.z) * (x1.z - x2.z));\n"
     "    return norm3df(x1.x - x2.x, x1.y - x2.y, x1.z - x2.z);\n",
     "__device__ inline float euclideanDist3(const float3 x1, const float3 x2)\n{\n"
     "    // return sqrtf((x1.x - x2.x) * (x1.x - x2.x) + (x1.y - x2.y) * (x1.y - x2.y) + (x1.z - x2.z) * (x1.z - x2.z));\n"
     "    return cheshireNorm3(x1.x - x2.x, x1.y - x2.y, x1.z - x2.z);  // cheshire (step 11a): norm3df's result, above\n"),
    ("__device__ inline float euclideanDist3(const float4 x1, const float4 x2)\n{\n"
     "    // return sqrtf((x1.x - x2.x) * (x1.x - x2.x) + (x1.y - x2.y) * (x1.y - x2.y) + (x1.z - x2.z) * (x1.z - x2.z));\n"
     "    return norm3df(x1.x - x2.x, x1.y - x2.y, x1.z - x2.z);\n",
     "__device__ inline float euclideanDist3(const float4 x1, const float4 x2)\n{\n"
     "    // return sqrtf((x1.x - x2.x) * (x1.x - x2.x) + (x1.y - x2.y) * (x1.y - x2.y) + (x1.z - x2.z) * (x1.z - x2.z));\n"
     "    return cheshireNorm3(x1.x - x2.x, x1.y - x2.y, x1.z - x2.z);  // cheshire (step 11a): norm3df's result, above\n"),
]

STEP11A_DSV = [
    ("#include <map>\n", "#include <map>\n#include <mutex>  // cheshire: step 11a\n#include <set>\n"),
    ("__host__ void cuda_volumeInitialize(CudaDeviceMemoryPitched<TSim, 3>& inout_volume_dmp, TSim value, cudaStream_t stream)\n",
     r"""// cheshire (step 11a): CHESHIRE_DEPTHMAP_LEN3 for the colour distances (device/color.cuh), read and announced once.
// Off, each device's cheshireLen3On_d is cleared once, before the first kernel that measures a colour distance on it:
// the launchers of the similarity volume, of its refinement and of the SGM aggregation call this first. The clear is
// hipMemcpyToSymbol itself, which resolves the symbol on the current device - not the shim's cudaMemcpyToSymbol, whose
// address cache is per symbol.
static void cheshireLen3Configure()
{
#ifdef CHESHIRE_HIP
    static const bool on = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_LEN3", true);
    static std::once_flag announced;
    std::call_once(announced, [] {
        if (on)
            ALICEVISION_LOG_INFO("cheshire: depth map colour distances in single precision (exact: norm3df's own steps without"
                                 " its double-precision exponent; CHESHIRE_DEPTHMAP_LEN3=0 for norm3df)");
        else
            ALICEVISION_LOG_INFO("cheshire: depth map colour distances by norm3df (CHESHIRE_DEPTHMAP_LEN3=0)");
    });
    if (on)
        return;
    static std::mutex clearedMutex;
    static std::set<int> cleared;
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    THROW_ON_CUDA_ERROR(err, "Failed to get the current device");
    const std::lock_guard<std::mutex> lock(clearedMutex);
    if (cleared.insert(device).second)
    {
        const int off = 0;
        err = hipMemcpyToSymbol(HIP_SYMBOL(cheshireLen3On_d), &off, sizeof(off), 0, hipMemcpyHostToDevice);
        THROW_ON_CUDA_ERROR(err, "Failed to clear the colour distances' switch");
    }
#else
    static std::once_flag announced;
    std::call_once(announced, [] { ALICEVISION_LOG_INFO("cheshire: depth map colour distances by CUDA's norm3df"); });
#endif
}

__host__ void cuda_volumeInitialize(CudaDeviceMemoryPitched<TSim, 3>& inout_volume_dmp, TSim value, cudaStream_t stream)
"""),
    ("    const dim3 block = getMaxPotentialBlockSize(volume_computeSimilarity_kernel);\n",
     "    cheshireLen3Configure();  // cheshire (step 11a)\n"
     "    const dim3 block = getMaxPotentialBlockSize(volume_computeSimilarity_kernel);\n"),
    ("    const dim3 block = getMaxPotentialBlockSize(volume_refineSimilarity_kernel);\n",
     "    cheshireLen3Configure();  // cheshire (step 11a)\n"
     "    const dim3 block = getMaxPotentialBlockSize(volume_refineSimilarity_kernel);\n"),
    ("    CudaSize<3> volDim = in_volSim_dmp.getSize();\n",
     "    cheshireLen3Configure();  // cheshire (step 11a)\n"
     "    CudaSize<3> volDim = in_volSim_dmp.getSize();\n"),
]

STEP11B_MATRIX = [
    ("    float3 p = M3x4mulV3(M3x4, V);\n    const float pzInv =  __fdividef(1.0f, p.z);\n"
     "    return make_float2(p.x * pzInv, p.y * pzInv);\n}\n",
     r"""    float3 p = M3x4mulV3(M3x4, V);
    const float pzInv =  __fdividef(1.0f, p.z);
    return make_float2(p.x * pzInv, p.y * pzInv);
}

// cheshire (step 11b): the patch samples' projections with an exact reciprocal. On HIP __fdividef(1.0f, z) is a
// correctly rounded division (HIP divides correctly rounded by default): v_div_scale twice, v_rcp_f32, five FMAs,
// v_div_fmas and v_div_fixup, eleven instructions, and every patch sample projects its point into both cameras.
// cheshireRcp is Markstein's correction of the hardware reciprocal: y = v_rcp_f32(z), r = fma(-z, y, 1), fma(y, r, y).
// For any y within one ulp of 1/z it gives the correctly rounded 1/z - the division's result - except when z's
// significand is all ones, where the y half an ulp below makes a tie that rounds to even on the wrong side. That
// significand, and every z outside [2^-126, 2^126) (zero, denormal, a denormal reciprocal, inf, NaN), take the
// division itself. AMD documents v_rcp_f32 as accurate to one ulp. hip/tests/rcp checks the correction for every
// significand and every y within one ulp (the nearest wrong one is 1.5 ulp away), and the function on all 2^32 bit
// patterns on the card (an RX 9070: no difference); 1.47x the division's throughput there. CHESHIRE_DEPTHMAP_RCP=0 for
// the division (cheshireRcpConfigure, deviceSimilarityVolume.cu, clears the flag); CUDA builds keep project3DPoint.
#ifdef CHESHIRE_HIP
__constant__ int cheshireRcpOn_d = 1;

__device__ __forceinline__ float cheshireRcp(float z)
{
    const float az = fabsf(z);
    if ((az >= 0x1p-126f) & (az < 0x1p126f) & ((__float_as_uint(z) & 0x7fffffu) != 0x7fffffu))  // one branch, NaN fails
    {
        const float y = __builtin_amdgcn_rcpf(z);
        const float r = fmaf(-z, y, 1.0f);
        return fmaf(y, r, y);
    }
    return __fdividef(1.0f, z);
}

__device__ inline float2 cheshireProject3DPoint(const float* M3x4, const float3& V)
{
    if (!cheshireRcpOn_d)
        return project3DPoint(M3x4, V);
    const float3 p = M3x4mulV3(M3x4, V);
    const float pzInv = cheshireRcp(p.z);
    return make_float2(p.x * pzInv, p.y * pzInv);
}
#else
__device__ inline float2 cheshireProject3DPoint(const float* M3x4, const float3& V) { return project3DPoint(M3x4, V); }
#endif
"""),
]

# the patch samples' projections, three pairs (compNCCby3DptsYK and both loops of its custom patch pattern variant)
STEP11B_PATCH_ALL = [
    ("project3DPoint(rcDeviceCamParams.P, p);", "cheshireProject3DPoint(rcDeviceCamParams.P, p);  // cheshire (step 11b)"),
    ("project3DPoint(tcDeviceCamParams.P, p);", "cheshireProject3DPoint(tcDeviceCamParams.P, p);  // cheshire (step 11b)"),
]

STEP11B_DSV = [
    ("__host__ void cuda_volumeInitialize(CudaDeviceMemoryPitched<TSim, 3>& inout_volume_dmp, TSim value, cudaStream_t stream)\n",
     r"""// cheshire (step 11b): CHESHIRE_DEPTHMAP_RCP for the patch samples' projections (device/matrix.cuh), as 11a's switch:
// read and announced once; off, each device's cheshireRcpOn_d is cleared once, before the similarity volume's or its
// refinement's first kernel on it.
static void cheshireRcpConfigure()
{
#ifdef CHESHIRE_HIP
    static const bool on = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_RCP", true);
    static std::once_flag announced;
    std::call_once(announced, [] {
        if (on)
            ALICEVISION_LOG_INFO("cheshire: depth map projections' reciprocals by the corrected hardware reciprocal (exact: the"
                                 " division's result; CHESHIRE_DEPTHMAP_RCP=0 for the division)");
        else
            ALICEVISION_LOG_INFO("cheshire: depth map projections' reciprocals by the division (CHESHIRE_DEPTHMAP_RCP=0)");
    });
    if (on)
        return;
    static std::mutex clearedMutex;
    static std::set<int> cleared;
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    THROW_ON_CUDA_ERROR(err, "Failed to get the current device");
    const std::lock_guard<std::mutex> lock(clearedMutex);
    if (cleared.insert(device).second)
    {
        const int off = 0;
        err = hipMemcpyToSymbol(HIP_SYMBOL(cheshireRcpOn_d), &off, sizeof(off), 0, hipMemcpyHostToDevice);
        THROW_ON_CUDA_ERROR(err, "Failed to clear the projections' switch");
    }
#else
    static std::once_flag announced;
    std::call_once(announced, [] { ALICEVISION_LOG_INFO("cheshire: depth map projections' reciprocals by CUDA's __fdividef"); });
#endif
}

__host__ void cuda_volumeInitialize(CudaDeviceMemoryPitched<TSim, 3>& inout_volume_dmp, TSim value, cudaStream_t stream)
"""),
    ("    cheshireLen3Configure();  // cheshire (step 11a)\n"
     "    const dim3 block = getMaxPotentialBlockSize(volume_computeSimilarity_kernel);\n",
     "    cheshireLen3Configure();  // cheshire (step 11a)\n"
     "    cheshireRcpConfigure();  // cheshire (step 11b)\n"
     "    const dim3 block = getMaxPotentialBlockSize(volume_computeSimilarity_kernel);\n"),
    ("    cheshireLen3Configure();  // cheshire (step 11a)\n"
     "    const dim3 block = getMaxPotentialBlockSize(volume_refineSimilarity_kernel);\n",
     "    cheshireLen3Configure();  // cheshire (step 11a)\n"
     "    cheshireRcpConfigure();  // cheshire (step 11b)\n"
     "    const dim3 block = getMaxPotentialBlockSize(volume_refineSimilarity_kernel);\n"),
]

STEP11C_MATRIX = [
    ("__device__ inline float angleBetwABandAC(const float3& A, const float3& B, const float3& C)\n",
     r"""// cheshire (step 11c): the colour optimisation's angles without double precision. angleBetwABandAC returns
// float(fabs(acos(double(x))) / (CUDART_PI / 180.0)): OCML's double acos and a correctly rounded double division, about
// 65 FP64 instructions, twice per pixel and iteration of the colour optimisation, which ran at the card's FP64 rate.
// cheshireAngleDegreesFast computes acos(x) * 180/pi in float-float arithmetic from IEEE operations only (adds,
// multiplies, FMAs, a correctly rounded sqrtf and division): no hardware approximation, so the same bits on every card.
// It evaluates OCML's own asin polynomial (its double coefficients split into float pairs): asin(s) = s + s z P(z), with
// (s, z) = (x, x^2) for |x| < 0.5, where acos = pi/2 - asin(x), and (sqrt(t), t), t = (1 - |x|)/2, otherwise, where
// acos = 2 asin(s) or pi - 2 asin(s); one path for both, no branch. P's terms from z^6 on are summed in float, the rest
// in float-float. The estimate g = g.hi + g.lo is used as g.hi only when every value within 2^-40 g.hi of it rounds to
// g.hi; x = -1 and 1 give 180 and +0, the values OCML's special cases make of them; otherwise - and for |x| > 1 and NaN -
// upstream's double path runs. hip/tests/acos runs all 2^32 bit patterns through both on the card (an RX 9070): no
// difference; the estimate's largest error against the double reference is 2^-43.5, and the double path ran for 4 in a
// million inputs within (-1, 1). A card's double reference is within a few double ulps of the true value (OpenCL bounds
// a double acos by 4), so two cards' differ by under 2^-49: a g.hi used is the reference's float on every card.
// CHESHIRE_DEPTHMAP_ACOS=0 for the double path (cheshireAcosConfigure, deviceDepthSimilarityMap.cu, clears the flag);
// CUDA builds keep it.
#ifdef CHESHIRE_HIP
__constant__ int cheshireAcosOn_d = 1;

struct CheshireFF
{
    float hi, lo;
};

__device__ __forceinline__ CheshireFF cheshireFFTwoSum(float a, float b)
{
#pragma clang fp contract(off)
    const float s = a + b;
    const float bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

__device__ __forceinline__ CheshireFF cheshireFFQuickSum(float a, float b)  // |a| >= |b|, or a == 0
{
#pragma clang fp contract(off)
    const float s = a + b;
    return {s, b - (s - a)};
}

__device__ __forceinline__ CheshireFF cheshireFFAdd(CheshireFF a, CheshireFF b)
{
#pragma clang fp contract(off)
    const CheshireFF s = cheshireFFTwoSum(a.hi, b.hi);
    return cheshireFFQuickSum(s.hi, s.lo + (a.lo + b.lo));
}

__device__ __forceinline__ CheshireFF cheshireFFMul(CheshireFF a, CheshireFF b)
{
#pragma clang fp contract(off)
    const float p = a.hi * b.hi;
    return cheshireFFQuickSum(p, fmaf(a.lo, b.hi, fmaf(a.hi, b.lo, fmaf(a.hi, b.hi, -p))));
}

// true, and the degrees in out, when every value within the margin of the float-float estimate rounds to the same float
__device__ __forceinline__ bool cheshireAngleDegreesFast(float x, float& out, CheshireFF* estimate = nullptr)
{
#pragma clang fp contract(off)
    const float ax = fabsf(x);
    const bool wide = ax >= 0.5f;
    const float t = (1.0f - ax) * 0.5f;  // exact for |x| in [0.5, 1]
    const float sh = sqrtf(t);           // correctly rounded (HIP's default)
    const float sl = sh > 0.0f ? fmaf(-sh, sh, t) / (sh + sh) : 0.0f;
    const float x2 = x * x;
    const CheshireFF z = wide ? CheshireFF{t, 0.0f} : CheshireFF{x2, fmaf(x, x, -x2)};
    const CheshireFF s = wide ? CheshireFF{sh, sl} : CheshireFF{x, 0.0f};
    // OCML's polynomial for asin(s) = s + s z P(z), z in [0, 1/4]: c11 .. c6 in float, c5 .. c0 in float-float
    float q = fmaf(z.hi, 0x1.05985ap-5f, -0x1.0a5a38p-6f);
    q = fmaf(z.hi, q, 0x1.405214p-6f);
    q = fmaf(z.hi, q, 0x1.ab3a0ap-8f);
    q = fmaf(z.hi, q, 0x1.8ed60ap-7f);
    q = fmaf(z.hi, q, 0x1.c6fa84p-7f);
    CheshireFF p = cheshireFFAdd({0x1.1c6c12p-6f, -0x1.c46692p-31f}, cheshireFFMul(z, {q, 0.0f}));
    p = cheshireFFAdd({0x1.6e89f0p-6f, 0x1.415b5ap-31f}, cheshireFFMul(z, p));
    p = cheshireFFAdd({0x1.f1c72cp-6f, 0x1.9a2590p-32f}, cheshireFFMul(z, p));
    p = cheshireFFAdd({0x1.6db6dcp-5f, -0x1.7c6368p-30f}, cheshireFFMul(z, p));
    p = cheshireFFAdd({0x1.333334p-4f, -0x1.992054p-29f}, cheshireFFMul(z, p));
    p = cheshireFFAdd({0x1.555556p-3f, -0x1.555590p-28f}, cheshireFFMul(z, p));
    const CheshireFF a = cheshireFFAdd(s, cheshireFFMul(s, cheshireFFMul(z, p)));
    // acos: pi/2 - asin(x) near 0; 2 asin(s) for x >= 0.5; pi - 2 asin(s) for x <= -0.5
    const CheshireFF base = wide ? (x > 0.0f ? CheshireFF{0.0f, 0.0f} : CheshireFF{0x1.921fb6p+1f, -0x1.777a5cp-24f})
                                : CheshireFF{0x1.921fb6p+0f, -0x1.777a5cp-25f};
    const float m = wide ? (x > 0.0f ? 2.0f : -2.0f) : -1.0f;
    const CheshireFF r = cheshireFFAdd(base, {m * a.hi, m * a.lo});
    const CheshireFF g = cheshireFFMul(r, {0x1.ca5dc2p+5f, -0x1.670f82p-21f});  // 180 / pi
    if (estimate)
        *estimate = g;
    // the float g.hi stands for every value in (g.hi - below, g.hi + half): half an ulp each way, a quarter below a power
    // of two
    const float half = __uint_as_float(__float_as_uint(g.hi) & 0x7f800000u) * 0x1p-24f;
    const float below = (__float_as_uint(g.hi) & 0x7fffffu) == 0u ? 0.5f * half : half;
    const float margin = g.hi * 0x1p-40f;
    // x = -1 and 1: OCML returns pi (its double) and 0 for them, so the reference is 180 and +0 on every card
    out = x == -1.0f ? 180.0f : (x == 1.0f ? 0.0f : g.hi);
    return ((ax < 1.0f) & (g.lo + margin < half) & (g.lo - margin > -below)) | (ax == 1.0f);
}
#endif

__device__ inline float angleBetwABandAC(const float3& A, const float3& B, const float3& C)
"""),
    ("    const double x = double(V1.x * V2.x + V1.y * V2.y + V1.z * V2.z);\n",
     "#ifdef CHESHIRE_HIP\n"
     "    // cheshire (step 11c): the degrees without double precision where they are certain (above)\n"
     "    const float cheshireCos = V1.x * V2.x + V1.y * V2.y + V1.z * V2.z;\n"
     "    float cheshireDegrees;\n"
     "    if (cheshireAcosOn_d && cheshireAngleDegreesFast(cheshireCos, cheshireDegrees))\n"
     "        return cheshireDegrees;\n"
     "    const double x = double(cheshireCos);\n"
     "#else\n"
     "    const double x = double(V1.x * V2.x + V1.y * V2.y + V1.z * V2.z);\n"
     "#endif\n"),
]

STEP11C_DDSM = [
    ("#include <tuple>\n", "#include <tuple>\n#include <set>  // cheshire: step 11c\n"),
    ("__host__ void cuda_depthSimMapCopyDepthOnly(CudaDeviceMemoryPitched<float2, 2>& out_depthSimMap_dmp,\n",
     r"""// cheshire (step 11c): CHESHIRE_DEPTHMAP_ACOS for the colour optimisation's angles (device/matrix.cuh), as 11a's
// switch: read and announced once; off, each device's cheshireAcosOn_d is cleared once, before its first colour
// optimisation.
static void cheshireAcosConfigure()
{
#ifdef CHESHIRE_HIP
    static const bool on = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_ACOS", true);
    static std::once_flag announced;
    std::call_once(announced, [] {
        if (on)
            ALICEVISION_LOG_INFO("cheshire: depth map colour optimisation's angles in float-float (exact: the double path's"
                                 " float, which runs where a float is not certain; CHESHIRE_DEPTHMAP_ACOS=0 for it alone)");
        else
            ALICEVISION_LOG_INFO("cheshire: depth map colour optimisation's angles in double precision (CHESHIRE_DEPTHMAP_ACOS=0)");
    });
    if (on)
        return;
    static std::mutex clearedMutex;
    static std::set<int> cleared;
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    THROW_ON_CUDA_ERROR(err, "Failed to get the current device");
    const std::lock_guard<std::mutex> lock(clearedMutex);
    if (cleared.insert(device).second)
    {
        const int off = 0;
        err = hipMemcpyToSymbol(HIP_SYMBOL(cheshireAcosOn_d), &off, sizeof(off), 0, hipMemcpyHostToDevice);
        THROW_ON_CUDA_ERROR(err, "Failed to clear the angles' switch");
    }
#else
    static std::once_flag announced;
    std::call_once(announced, [] { ALICEVISION_LOG_INFO("cheshire: depth map colour optimisation's angles in CUDA's double precision"); });
#endif
}

__host__ void cuda_depthSimMapCopyDepthOnly(CudaDeviceMemoryPitched<float2, 2>& out_depthSimMap_dmp,
"""),
    ("    out_optimizeDepthSimMap_dmp.copyFrom(in_sgmDepthPixSizeMap_dmp, stream);\n",
     "    cheshireAcosConfigure();  // cheshire (step 11c)\n"
     "    out_optimizeDepthSimMap_dmp.copyFrom(in_sgmDepthPixSizeMap_dmp, stream);\n"),
]

# 12a: the depth map's image uploads on a stream of their own, refilled in place (no allocation, free or device-wide wait)
STEP12A_MA_HPP = [
    ("/**\n * @brief Create a debug flat image (of all levels) from a given CUDA mipmapped array texture object.\n",
     r"""#ifdef CHESHIRE_HIP
/**
 * @brief cheshire (step 12a): one texture per level 0 .. levels - 2 of a mipmapped array, each the texture
 * cuda_createMipmappedArrayFromImage creates for the previous level while it builds the next, kept with the array.
 */
extern void cuda_cheshireCreateLevelTextures(const cudaMipmappedArray_t in_mipmappedArray, const unsigned int levels,
                                             cudaTextureObject_t* out_levelTex);

/**
 * @brief cheshire (step 12a): cuda_createMipmappedArrayFromImage's level-0 copy and level builds into an existing mipmapped
 * array of the same size, on a stream, with the array's kept level textures and kept level buffers (level l's size at
 * levelBuf[l - 1]): the same kernel and copies, without an allocation, a free or a device-wide wait. The caller
 * synchronises the stream.
 */
extern void cuda_cheshireFillMipmappedArrayAsync(const cudaMipmappedArray_t mipmappedArray,
                                                 const CudaDeviceMemoryPitched<CudaRGBA, 2>& in_img_dmp,
                                                 const unsigned int levels,
                                                 const cudaTextureObject_t* levelTex,
                                                 CudaDeviceMemoryPitched<CudaRGBA, 2>* const* levelBuf,
                                                 cudaStream_t stream);

/**
 * @brief cheshire (step 12a): cuda_createMipmappedArrayFromImage's allocation alone (the array of a slot's first image,
 * counted in the bridge the same way), for cuda_cheshireFillMipmappedArrayAsync to fill.
 */
extern void cuda_cheshireAllocateMipmappedArray(cudaMipmappedArray_t* out_mipmappedArrayPtr, size_t width, size_t height, const unsigned int levels);
#endif

/**
 * @brief Create a debug flat image (of all levels) from a given CUDA mipmapped array texture object.
"""),
]

STEP12A_MA_CU = [
    ("__host__ void cuda_createMipmappedArrayDebugFlatImage(CudaDeviceMemoryPitched<CudaRGBA, 2>& out_flatImage_dmp,\n",
     r"""#ifdef CHESHIRE_HIP
// cheshire (step 12a): see deviceMipmappedArray.hpp. The texture descriptor is cuda_createMipmappedArrayFromImage's
// previousLevel_tex; created once per array, as long as the array lives (DeviceMipmapImage), where that function creates
// and destroys one per level per image (and HIP's texture teardown waits for the whole device).
__host__ void cuda_cheshireCreateLevelTextures(const cudaMipmappedArray_t in_mipmappedArray, const unsigned int levels,
                                               cudaTextureObject_t* out_levelTex)
{
    for (unsigned int l = 0; l + 1 < levels; ++l)
    {
        cudaArray_t levelArray;
        CHECK_CUDA_RETURN_ERROR(cudaGetMipmappedArrayLevel(&levelArray, in_mipmappedArray, l));

        cudaResourceDesc texRes;
        memset(&texRes, 0, sizeof(cudaResourceDesc));
        texRes.resType = cudaResourceTypeArray;
        texRes.res.array.array = levelArray;

        cudaTextureDesc texDescr;
        memset(&texDescr, 0, sizeof(cudaTextureDesc));
        texDescr.normalizedCoords = 1;
        texDescr.filterMode = cudaFilterModeLinear;
        texDescr.addressMode[0] = cudaAddressModeClamp;
        texDescr.addressMode[1] = cudaAddressModeClamp;
        texDescr.addressMode[2] = cudaAddressModeClamp;
#ifdef ALICEVISION_DEPTHMAP_TEXTURE_USE_UCHAR
        texDescr.readMode = cudaReadModeNormalizedFloat;
#else
        texDescr.readMode = cudaReadModeElementType;
#endif
        CHECK_CUDA_RETURN_ERROR(cudaCreateTextureObject(&out_levelTex[l], &texRes, &texDescr, nullptr));
    }
}

__host__ void cuda_cheshireFillMipmappedArrayAsync(const cudaMipmappedArray_t mipmappedArray,
                                                   const CudaDeviceMemoryPitched<CudaRGBA, 2>& in_img_dmp,
                                                   const unsigned int levels,
                                                   const cudaTextureObject_t* levelTex,
                                                   CudaDeviceMemoryPitched<CudaRGBA, 2>* const* levelBuf,
                                                   cudaStream_t stream)
{
    const CudaSize<2>& in_imgSize = in_img_dmp.getSize();

    // level 0: the image (cuda_createMipmappedArrayFromImage's cudaMemcpy3D of the same rows)
    cudaArray_t level0;
    CHECK_CUDA_RETURN_ERROR(cudaGetMipmappedArrayLevel(&level0, mipmappedArray, 0));
    CHECK_CUDA_RETURN_ERROR(cudaMemcpy2DToArrayAsync(level0, 0, 0, in_img_dmp.getBytePtr(), in_img_dmp.getPitch(), in_imgSize.x() * sizeof(CudaRGBA),
                                                     in_imgSize.y(), cudaMemcpyDeviceToDevice, stream));

    // each level from the previous one: the same kernel into the level's buffer, then into the array
    size_t width = in_imgSize.x();
    size_t height = in_imgSize.y();
    for (size_t l = 1; l < levels; ++l)
    {
        width /= 2;
        height /= 2;
        CudaDeviceMemoryPitched<CudaRGBA, 2>& level_dmp = *levelBuf[l - 1];
        const dim3 block(16, 16, 1);
        const dim3 grid(divUp(width, block.x), divUp(height, block.y), 1);
        createMipmappedArrayLevelToBuffer_kernel<2 /* radius */><<<grid, block, 0, stream>>>(level_dmp.getBuffer(), level_dmp.getPitch(), levelTex[l - 1],
                                                                                             (unsigned int)(width), (unsigned int)(height));
        CHECK_CUDA_ERROR();
        cudaArray_t currentLevelArray;
        CHECK_CUDA_RETURN_ERROR(cudaGetMipmappedArrayLevel(&currentLevelArray, mipmappedArray, l));
        CHECK_CUDA_RETURN_ERROR(cudaMemcpy2DToArrayAsync(currentLevelArray, 0, 0, level_dmp.getBytePtr(), level_dmp.getPitch(), width * sizeof(CudaRGBA),
                                                         height, cudaMemcpyDeviceToDevice, stream));
    }
}

__host__ void cuda_cheshireAllocateMipmappedArray(cudaMipmappedArray_t* out_mipmappedArrayPtr, size_t width, size_t height, const unsigned int levels)
{
    const cudaExtent imgSize = make_cudaExtent(width, height, 0);
#ifdef ALICEVISION_DEPTHMAP_TEXTURE_USE_HALF
    const cudaChannelFormatDesc desc = cudaCreateChannelDescHalf4();
#else
    const cudaChannelFormatDesc desc = cudaCreateChannelDesc<CudaRGBA>();
#endif
    CHECK_CUDA_RETURN_ERROR(cudaMallocMipmappedArray(out_mipmappedArrayPtr, &desc, imgSize, levels));
#if !defined(CHESHIRE_EMULATE_MIPMAP)
    {
        size_t bytes = 0, w = width, h = height;
        for (unsigned l = 0; l < levels; ++l)
        {
            bytes += w * h * sizeof(CudaRGBA);
            w = w > 1 ? w / 2 : 1;
            h = h > 1 ? h / 2 : 1;
        }
        cheshire::bridge::noteExternal(*out_mipmappedArrayPtr, bytes, cheshire::bridge::Class::Image);
    }
#endif
}
#endif

__host__ void cuda_createMipmappedArrayDebugFlatImage(CudaDeviceMemoryPitched<CudaRGBA, 2>& out_flatImage_dmp,
"""),
]

STEP12A_DMI_HPP = [
    ("namespace aliceVision {\nnamespace depthMap {\n\n/**\n * @class Device mipmap image\n",
     r"""namespace aliceVision {
namespace depthMap {

#ifdef CHESHIRE_HIP
// cheshire (step 12a): CHESHIRE_DEPTHMAP_UPLOAD_STREAM (default on): the depth map's image uploads on a stream of their own,
// each cache slot refilled in place (DeviceCache.cpp); read once
inline bool cheshireUploadStreamOn()
{
    static const bool on = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_UPLOAD_STREAM", true);
    return on;
}
#endif

/**
 * @class Device mipmap image
"""),
    ("    /**\n     * @brief Get the corresponding mipmap image level of the given downscale\n",
     r"""#ifdef CHESHIRE_HIP
    /**
     * @brief cheshire (step 12a): can cheshireRefill take an image of this size at these downscales? Its array and texture
     * have that size and levels, and its level textures were kept (level 0 at the image's own scale, minDownscale 1).
     */
    bool cheshireCanRefill(size_t width, size_t height, int minDownscale, int maxDownscale) const;

    /**
     * @brief cheshire (step 12a): can the slot take an image of this size at these downscales by cheshireRefill, either
     * now or after cheshireAllocate (a slot without an array yet)?
     */
    bool cheshireCanTake(size_t width, size_t height, int minDownscale, int maxDownscale) const;

    /**
     * @brief cheshire (step 12a): for a slot's first image, the array, its texture and its level textures that
     * fillFromDevice() would make, unfilled, for cheshireRefill; false (nothing done) when the slot has an array already
     * or cheshireRefill cannot take these downscales.
     */
    bool cheshireAllocate(size_t width, size_t height, int minDownscale, int maxDownscale);

    /**
     * @brief cheshire (step 12a): fillFromDevice() of an image of the array's size, into the same array and texture, on a
     * stream: the colour conversion in place, then cuda_cheshireFillMipmappedArrayAsync with the kept level textures and
     * the caller's level buffers. The caller synchronises the stream.
     */
    void cheshireRefill(CudaDeviceMemoryPitched<CudaRGBA, 2>& inout_img_dmp, cudaStream_t stream, CudaDeviceMemoryPitched<CudaRGBA, 2>* const* levelBuf);

    unsigned int cheshireLevels() const { return _levels; }
#endif

    /**
     * @brief Get the corresponding mipmap image level of the given downscale
"""),
    ("    size_t _height = 0;                              //< original image buffer height (no downscale)\n",
     "    size_t _height = 0;                              //< original image buffer height (no downscale)\n"
     "#ifdef CHESHIRE_HIP\n"
     "    std::vector<cudaTextureObject_t> _cheshireLevelTex;  //< cheshire (step 12a): levels 0 .. _levels - 2, kept with the array\n"
     "    void cheshireMakeLevelTextures();\n"
     "    void cheshireDropLevelTextures() noexcept;\n"
     "#endif\n"),
    ("#include <memory>  // cheshire (step 6d)\n", "#include <memory>  // cheshire (step 6d)\n#include <vector>  // cheshire (step 12a)\n"),
]

STEP12A_DMI_CPP = [
    ("    // free mipmapped array\n    if (_mipmappedArray != nullptr)\n        {\n",
     "#ifdef CHESHIRE_HIP\n    cheshireDropLevelTextures();  // cheshire (step 12a)\n#endif\n"
     "    // free mipmapped array\n    if (_mipmappedArray != nullptr)\n        {\n"),
    ("    // destroy previous mipmapped array\n    if (_mipmappedArray != nullptr)\n        {\n",
     "#ifdef CHESHIRE_HIP\n    cheshireDropLevelTextures();  // cheshire (step 12a)\n#endif\n"
     "    // destroy previous mipmapped array\n    if (_mipmappedArray != nullptr)\n        {\n"),
    ("    if (_mipmappedArray != nullptr)\n    {\n        cheshire::bridge::forgetExternal(_mipmappedArray);\n",
     "#ifdef CHESHIRE_HIP\n    cheshireDropLevelTextures();  // cheshire (step 12a)\n#endif\n"
     "    if (_mipmappedArray != nullptr)\n    {\n        cheshire::bridge::forgetExternal(_mipmappedArray);\n"),
    ("float DeviceMipmapImage::getLevel(unsigned int downscale) const\n",
     r"""#ifdef CHESHIRE_HIP
// cheshire (step 12a): the level textures kept with the array, for cheshireRefill; made only when the uploads use them
void DeviceMipmapImage::cheshireMakeLevelTextures()
{
    if (!cheshireUploadStreamOn() || _levels < 2)
        return;
    _cheshireLevelTex.assign(_levels - 1, 0);
    cuda_cheshireCreateLevelTextures(_mipmappedArray, _levels, _cheshireLevelTex.data());
}

void DeviceMipmapImage::cheshireDropLevelTextures() noexcept
{
    for (cudaTextureObject_t t : _cheshireLevelTex)
        if (t != 0)
            CHECK_CUDA_RETURN_ERROR_NOEXCEPT(cudaDestroyTextureObject(t));
    _cheshireLevelTex.clear();
}

bool DeviceMipmapImage::cheshireCanRefill(size_t width, size_t height, int minDownscale, int maxDownscale) const
{
    return _mipmappedArray != nullptr && _textureObject != 0 && _levels >= 2 && _cheshireLevelTex.size() + 1 == _levels && minDownscale == 1 &&
           _minDownscale == unsigned(minDownscale) && _maxDownscale == unsigned(maxDownscale) && _width == width && _height == height &&
           _levels == unsigned(log2(maxDownscale / minDownscale) + 1);
}

bool DeviceMipmapImage::cheshireCanTake(size_t width, size_t height, int minDownscale, int maxDownscale) const
{
    if (_mipmappedArray != nullptr)
        return cheshireCanRefill(width, height, minDownscale, maxDownscale);
    return _textureObject == 0 && cheshireUploadStreamOn() && minDownscale == 1 && unsigned(log2(maxDownscale / minDownscale) + 1) >= 2;
}

bool DeviceMipmapImage::cheshireAllocate(size_t width, size_t height, int minDownscale, int maxDownscale)
{
    if (_mipmappedArray != nullptr || !cheshireCanTake(width, height, minDownscale, maxDownscale))
        return false;
    // fillFromDevice()'s members and allocations, without its image
    _minDownscale = minDownscale;
    _maxDownscale = maxDownscale;
    _width = width;
    _height = height;
    _levels = log2(maxDownscale / minDownscale) + 1;
    cuda_cheshireAllocateMipmappedArray(&_mipmappedArray, _width, _height, _levels);
    cuda_createMipmappedArrayTexture(&_textureObject, _mipmappedArray, _levels);  // with its level textures:
    cheshireMakeLevelTextures();
    return true;
}

void DeviceMipmapImage::cheshireRefill(CudaDeviceMemoryPitched<CudaRGBA, 2>& inout_img_dmp, cudaStream_t stream,
                                       CudaDeviceMemoryPitched<CudaRGBA, 2>* const* levelBuf)
{
    // fillFromDevice() with minDownscale 1 is the colour conversion in place, then the array built from the image: the
    // same two steps into the kept array, whose texture object stays valid
    cuda_rgb2lab(inout_img_dmp, stream);
    cuda_cheshireFillMipmappedArrayAsync(_mipmappedArray, inout_img_dmp, _levels, _cheshireLevelTex.data(), levelBuf, stream);
}
#endif

float DeviceMipmapImage::getLevel(unsigned int downscale) const
"""),
]

STEP12A_DC_HPP = [
    ("        std::vector<std::unique_ptr<DeviceMipmapImage>> mipmaps;  //< cached device mipmap images\n",
     r"""        std::vector<std::unique_ptr<DeviceMipmapImage>> mipmaps;  //< cached device mipmap images
#ifdef CHESHIRE_HIP
        // cheshire (step 12a): the uploads' own stream and kept buffers (DeviceCache::addMipmapImage); destroyed before
        // the mipmaps
        struct CheshireUpload
        {
            cudaStream_t stream = nullptr;
            std::unique_ptr<CudaDeviceMemoryPitched<float4, 2>> fullRes;
            std::unique_ptr<CudaDeviceMemoryPitched<CudaRGBA, 2>> down;
            std::vector<std::unique_ptr<CudaDeviceMemoryPitched<CudaRGBA, 2>>> levels;
            ~CheshireUpload();
        };
        CheshireUpload cheshireUpload;
#endif
"""),
    ("    // private methods\n",
     "    // private methods\n"
     "#ifdef CHESHIRE_HIP\n"
     "    // cheshire (step 12a): refill a slot in place on the uploads' stream; false (nothing done) when it cannot (DeviceCache.cpp)\n"
     "    bool cheshireRefillSlot(SingleDeviceCache& dc, int slotId, const image::Image<image::RGBAfColor>& img, int s, int minDownscale, int maxDownscale);\n"
     "#endif\n"),
]

# 12b: the next batch's images uploaded during this batch's tiles, into slots the batch does not use
STEP12B_LRU = [
    ("    inline void clear()\n",
     r"""    // cheshire (step 12b): the cell insert() would take for a value not in the set and the value it would replace there
    // (-1 for an empty cell), without inserting; false for a set of size 0
    inline bool cheshirePeekVictim(int& position, T& victim) const
    {
        if (_max_size == 0)
            return false;
        if (int(_cache.size()) < _max_size)
        {
            position = int(_cache.size());
            victim = -1;
            return true;
        }
        victim = _cache.front();
        position = int(std::find(_owner.begin(), _owner.end(), victim) - _owner.begin());
        return true;
    }

    inline void clear()
"""),
]

STEP12B_DC_HPP = [
    ("    const int requestCameraParamsId(int camId, int downscale, const mvsUtils::MultiViewParams& mp);\n",
     r"""    const int requestCameraParamsId(int camId, int downscale, const mvsUtils::MultiViewParams& mp);

#ifdef CHESHIRE_HIP
    /**
     * @brief cheshire (step 12b): upload a camera's mipmap image ahead of its batch, into the slot the next insertion
     * would take, refilled in place on the uploads' stream (step 12a), when that slot holds no camera of inUse.
     * @return 1 uploaded; 0 already on the device; -1 refused, nothing changed (the slot holds a camera in use, or cannot
     * be refilled in place)
     */
    int cheshirePrefetchMipmapImage(int camId,
                                    int minDownscale,
                                    int maxDownscale,
                                    mvsUtils::ImagesCache<image::Image<image::RGBAfColor>>& imageCache,
                                    const mvsUtils::MultiViewParams& mp,
                                    const std::vector<int>& inUse);
#endif
"""),
]

STEP12B_DC_CPP = [
    ("#include <mutex>  // cheshire: step 12a\n", "#include <mutex>  // cheshire: step 12a\n#include <algorithm>  // cheshire: step 12b\n"),
    ("void DeviceCache::addMipmapImage(int camId,\n",
     r"""#ifdef CHESHIRE_HIP
// cheshire (step 12b): see DeviceCache.hpp. The slot is the one insert() would take: an empty one while the cache fills,
// then the least recently used, refused when it holds a camera of the running batch (inUse), whose kernels may still read
// it. Every check happens before the insertion, so a refusal changes nothing.
int DeviceCache::cheshirePrefetchMipmapImage(int camId,
                                             int minDownscale,
                                             int maxDownscale,
                                             mvsUtils::ImagesCache<image::Image<image::RGBAfColor>>& imageCache,
                                             const mvsUtils::MultiViewParams& mp,
                                             const std::vector<int>& inUse)
{
    SingleDeviceCache& dc = getCurrentDeviceCache();
    if (dc.mipmapCache.getIndex(camId) >= 0)
        return 0;
    static const bool downscaleCheck = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_DEVICE_DOWNSCALE_CHECK");
    if (!cheshireUploadStreamOn() || downscaleCheck || !imageCache.isFullResolution() || mp.getProcessDownscale() <= 1)
        return -1;  // the in-place refill is the device downscale's path (steps 6d, 12a)
    int victimSlot = -1, victimCam = -1;
    if (!dc.mipmapCache.cheshirePeekVictim(victimSlot, victimCam))
        return -1;
    if (std::find(inUse.begin(), inUse.end(), victimCam) != inUse.end())
        return -1;
    mvsUtils::ImagesCache<image::Image<image::RGBAfColor>>::ImgSharedPtr img = imageCache.getImg_sync(camId);
    const int s = mp.getProcessDownscale();
    if (!dc.mipmaps.at(victimSlot)->cheshireCanTake(img->width() / s, img->height() / s, minDownscale, maxDownscale))
        return -1;
    int slot = -1;
    dc.mipmapCache.insert(camId, &slot);
    if (slot != victimSlot)
        ALICEVISION_THROW_ERROR("cheshire: the device cache's prefetch took slot " << slot << ", not " << victimSlot);
    if (!cheshireRefillSlot(dc, slot, *img, s, minDownscale, maxDownscale))
        ALICEVISION_THROW_ERROR("cheshire: a prefetched device cache slot could not be refilled");
    return 1;
}
#endif

void DeviceCache::addMipmapImage(int camId,
"""),
]

STEP12B_DME = [
    ("static void cheshireDecodeImages(",
     r"""// cheshire (step 12b): CHESHIRE_DEPTHMAP_PREFETCH (default on; HIP, with step 12a's upload stream): the next batch's images
// uploaded during this batch's tiles (DeviceCache::cheshirePrefetchMipmapImage), announced once
static bool cheshirePrefetchOn()
{
#if defined(CHESHIRE_HIP)
    static const bool on = [] {
        const bool v = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_PREFETCH", true) && cheshireUploadStreamOn();
        if (v)
            ALICEVISION_LOG_INFO("cheshire: depth map images of the next batch uploaded during this batch's tiles, into slots it does not use "
                                 "(CHESHIRE_DEPTHMAP_PREFETCH=0 for at their batch's load)");
        else
            ALICEVISION_LOG_INFO("cheshire: depth map images uploaded at their batch's load (CHESHIRE_DEPTHMAP_PREFETCH=0 or CHESHIRE_DEPTHMAP_UPLOAD_STREAM=0)");
        return v;
    }();
    return on;
#else
    static const bool announced = [] {
        ALICEVISION_LOG_INFO("cheshire: depth map images uploaded at their batch's load (CUDA)");
        return true;
    }();
    (void)announced;
    return false;
#endif
}

static void cheshireDecodeImages("""),
    ("    deviceCache.build(nbMipmapImagesPerBatch, nbCamerasParamsPerBatch);\n",
     "    deviceCache.build(nbMipmapImagesPerBatch, nbCamerasParamsPerBatch);\n"
     "    cheshirePrefetchOn();  // cheshire (step 12b): announced before the first batch\n"),
    ("    std::future<void> cheshireDecodes;  // those decodes, waited for by the next batch's load\n",
     "    std::future<void> cheshireDecodes;  // those decodes, waited for by the next batch's load\n"
     "    std::vector<int> cheshirePrefetchList;  // cheshire (step 12b): the next batch's images decoded ahead, to upload during the tiles\n"
     "    std::size_t cheshirePrefetchPos = 0;\n"
     "    int cheshirePrefetched = 0;           // uploaded during the previous batch's tiles\n"),
    ("            const int cheshireAhead = cheshireDecodedAhead;\n            cheshireDecodedAhead = 0;\n",
     "            const int cheshireAhead = cheshireDecodedAhead;\n            cheshireDecodedAhead = 0;\n"
     "            if (cheshirePrefetched > 0)  // cheshire (step 12b)\n"
     "                ALICEVISION_LOG_INFO(\"cheshire: depth map batch \" << (b + 1) << \"/\" << nbBatches << \": \" << cheshirePrefetched\n"
     "                                                                  << \" images uploaded during the previous batch's tiles\");\n"
     "            cheshirePrefetched = 0;\n"
     "            cheshirePrefetchList.clear();\n"
     "            cheshirePrefetchPos = 0;\n"),
    ("            cheshireDecodedAhead = static_cast<int>(next.size());\n",
     "            cheshireDecodedAhead = static_cast<int>(next.size());\n"
     "            cheshirePrefetchList = next;  // cheshire (step 12b): uploaded during this batch's tiles once decoded\n"
     "            cheshirePrefetchPos = 0;\n"),
    ("        // compute each batch tile\n",
     "        std::vector<int> cheshireBatchInUse;  // cheshire (step 12b): this batch's and the next one's cameras, which a prefetch must not evict\n"
     "        // compute each batch tile\n"),
    ("                // copy Sgm depth/similarity map from device to host\n"
     "                tileDepthSimMap_hmh.copyFrom(sgm.getDeviceDepthSimMap(), deviceStreamManager.getStream(streamIndex));\n"
     "            }\n"
     "        }\n",
     r"""                // copy Sgm depth/similarity map from device to host
                tileDepthSimMap_hmh.copyFrom(sgm.getDeviceDepthSimMap(), deviceStreamManager.getStream(streamIndex));
            }

            // cheshire (step 12b): one of the next batch's images uploaded while the device runs this tile, once the images
            // decoded ahead (step 10k) are in the image cache, into a slot no camera of this batch holds; the rest at the
            // next batch's load. The next batch finds them on the device; the maps are the same.
#if defined(CHESHIRE_HIP)
            if (cheshirePrefetchPos < cheshirePrefetchList.size() && cheshirePrefetchOn())
            {
                if (cheshireDecodes.valid() && cheshireDecodes.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
                    cheshireDecodes.get();  // a decode's failure is raised here, as at the next batch's load
                if (!cheshireDecodes.valid())
                {
                    if (cheshireBatchInUse.empty())
                    {
                        cheshireBatchInUse = cheshireBatchCams(b);
                        const std::vector<int> nextCams = cheshireBatchCams(b + 1);  // nor one the next batch keeps
                        cheshireBatchInUse.insert(cheshireBatchInUse.end(), nextCams.begin(), nextCams.end());
                    }
                    const int r = deviceCache.cheshirePrefetchMipmapImage(cheshirePrefetchList[cheshirePrefetchPos], minMipmapDownscale, maxMipmapDownscale, ic,
                                                                         _mp, cheshireBatchInUse);
                    if (r < 0)
                        cheshirePrefetchPos = cheshirePrefetchList.size();  // refused: the rest at the next batch's load
                    else
                    {
                        cheshirePrefetched += r;
                        ++cheshirePrefetchPos;
                    }
                }
            }
#endif
        }
"""),
]

# 12c: a batch's load uploads each image as soon as it is decoded, while the rest of its group decodes
STEP12C_DME = [
    ("#include <mutex>\n", "#include <mutex>\n#include <condition_variable>  // cheshire: step 12c\n#include <aliceVision/image/cheshireExr.hpp>  // cheshire: step 12c\n"),
    ("void DepthMapEstimator::compute(int cudaDeviceId, const std::vector<int>& cams)\n",
     r"""// cheshire (step 12c): CHESHIRE_DEPTHMAP_LOAD_PIPELINE (default on; HIP): a batch's load uploads each image of a group as
// soon as it is decoded, while the rest of the group decodes, where it uploaded the group after the whole group's decode.
// Announced once.
static bool cheshireLoadPipelineOn()
{
#if defined(CHESHIRE_HIP)
    static const bool on = [] {
        const bool v = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_LOAD_PIPELINE", true);
        if (v)
            ALICEVISION_LOG_INFO("cheshire: depth map batch loads upload each image as soon as it is decoded "
                                 "(CHESHIRE_DEPTHMAP_LOAD_PIPELINE=0 for a group after its decode)");
        else
            ALICEVISION_LOG_INFO("cheshire: depth map batch loads upload a group after its decode (CHESHIRE_DEPTHMAP_LOAD_PIPELINE=0)");
        return v;
    }();
    return on;
#else
    static const bool announced = [] {
        ALICEVISION_LOG_INFO("cheshire: depth map batch loads upload a group after its decode (CUDA)");
        return true;
    }();
    (void)announced;
    return false;
#endif
}

#if defined(CHESHIRE_HIP)
// cheshire (step 12c): one group of a batch's load (no larger than the image cache). Its images already in the image
// cache (decoded ahead by 10k) are uploaded first, before any decode starts: a decode takes the cache's oldest slot and
// reuses its buffer in place, and those images are the oldest, so a decode running beside their upload could overwrite
// one while it is copied (0.4.3's round caught that: a band of one view from another camera's rows, once a run). Then the
// other images' decodes on a thread of their own, each file on its worker's thread (the shared pool would finish them all
// together), each uploaded by this thread as soon as it is decoded, the lowest index first; those decodes are all newer
// than anything else in the cache and no more than it holds, so none evicts another of them. The device cache receives
// the group's images in that order (upstream: the group's order), so its slots and its LRU order may differ; neither
// changes a map. Returns the decodes' wall time. A decode's failure is raised once the decodes are done, after the
// images decoded before it were uploaded; the run stops there either way.
static double cheshireDecodeAndUploadGroup(mvsUtils::ImagesCache<image::Image<image::RGBAfColor>>& ic, DeviceCache& deviceCache,
                                           const std::vector<int>& groupCams, int minDownscale, int maxDownscale, const mvsUtils::MultiViewParams& mp)
{
    std::vector<int> cams;  // the images the group decodes
    for (const int cam : groupCams)
    {
        if (ic.cheshireCached(cam))
            deviceCache.addMipmapImage(cam, minDownscale, maxDownscale, ic, mp);  // no decode is running
        else
            cams.push_back(cam);
    }
    if (cams.empty())
        return 0.0;
    const int n = static_cast<int>(cams.size());
    std::vector<char> state(static_cast<std::size_t>(n), 0);  // 0 decoding, 1 decoded, 2 failed, 3 uploaded
    std::mutex m;
    std::condition_variable cv;
    std::exception_ptr error;
    double decodeSeconds = 0.0;
    const int threads = std::max(1, omp_get_max_threads() - 1);  // one core left to this thread's uploads
    std::future<void> decodes = std::async(std::launch::async, [&]() {
        const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (int k = 0; k < n; ++k)
        {
            char s = 1;
            try
            {
                const image::ConcurrentLoadScope own;  // each file on its own thread: the pool would finish them all together
                ic.refreshImage_sync(cams[k]);
            }
            catch (...)
            {
                s = 2;
                std::lock_guard<std::mutex> lock(m);
                if (!error)
                    error = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(m);
                state[k] = s;
            }
            cv.notify_all();
        }
        decodeSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    });
    for (int uploaded = 0; uploaded < n; ++uploaded)
    {
        int next = -1;  // the first decoded image not uploaded yet
        {
            std::unique_lock<std::mutex> lock(m);
            cv.wait(lock, [&]() {
                for (int k = 0; k < n; ++k)
                {
                    if (state[k] == 2)
                        return true;
                    if (state[k] == 1 && next < 0)
                        next = k;
                }
                return next >= 0;
            });
            if (next < 0)
                break;  // a decode failed
            state[next] = 3;  // uploaded
        }
        deviceCache.addMipmapImage(cams[next], minDownscale, maxDownscale, ic, mp);
    }
    decodes.get();
    if (error)
        std::rethrow_exception(error);
    return decodeSeconds;
}
#endif

void DepthMapEstimator::compute(int cudaDeviceId, const std::vector<int>& cams)
"""),
    ("    cheshirePrefetchOn();  // cheshire (step 12b): announced before the first batch\n",
     "    cheshirePrefetchOn();  // cheshire (step 12b): announced before the first batch\n"
     "    cheshireLoadPipelineOn();  // cheshire (step 12c)\n"),
    ("                const auto tDecode0 = std::chrono::steady_clock::now();\n",
     "                const auto tDecode0 = std::chrono::steady_clock::now();\n"
     "#if defined(CHESHIRE_HIP)\n"
     "                if (!exrLoader && cheshireLoadPipelineOn())  // cheshire (step 12c): uploads during the group's decode\n"
     "                {\n"
     "                    decodeSeconds += cheshireDecodeAndUploadGroup(ic, deviceCache, std::vector<int>(newCams.begin() + g, newCams.begin() + g + nbGroup),\n"
     "                                                                  minMipmapDownscale, maxMipmapDownscale, _mp);\n"
     "                    continue;\n"
     "                }\n"
     "#endif\n"),
]

# 13a: the 7-point fits four at a time
STEP13A_F7_HPP = [
    ('        throw std::logic_error("Fundamental7PSolver does not support problem solving with weights.");\n    }\n};\n',
     r"""        throw std::logic_error("Fundamental7PSolver does not support problem solving with weights.");
    }

    /**
     * @brief cheshire (step 13a): solve() for n <= 4 minimal samples (seven correspondences each) at once: their
     * nullspaces through cheshireNullspace2Lanes (Eigen's SVD in AVX2 lanes, the same bits), the rest per sample as
     * solve() does it. The same models, in the same order, in models[0 .. n-1] (appended).
     */
    void cheshireSolve4(const Mat* const* x1, const Mat* const* x2, int n, std::vector<robustEstimation::Mat3Model>* models) const;

    /// cheshire (step 13a): whether cheshireSolve4 runs (the lanes on, CHESHIRE_QR_NULLSPACE off)
    static bool cheshireSolve4On();

    /// cheshire (step 13a): CHESHIRE_ACR_SVD_LANES_CHECK's count, printed by this library, where the fits are counted
    static void cheshireSolve4Report();
};
"""),
]

STEP13A_F7_CPP = [
    ("#include <aliceVision/numeric/algebra.hpp>\n",
     "#include <aliceVision/numeric/algebra.hpp>\n#include <aliceVision/numeric/cheshireJacobiSvd9.hpp>  // cheshire: step 13a\n"),
    # the nullspace's announcement, once per process whichever path fits first (solve, or cheshireSolve4 since 13a)
    ("void Fundamental7PSolver::solve(const Mat& x1, const Mat& x2, std::vector<robustEstimation::Mat3Model>& models) const\n",
     r"""// cheshire: CHESHIRE_QR_NULLSPACE, announced once per process on both paths (docs/04 marker rule); step 13a moved it out of
// solve() so that cheshireSolve4On() announces it too
static bool cheshireQrNullspaceOn()
{
    static const bool qr = ::cheshire::env::flag("CHESHIRE_QR_NULLSPACE");
    static const bool announced = []() {
        std::fprintf(stderr, qr ? "[cheshire] 7-point nullspace: Householder QR (CHESHIRE_QR_NULLSPACE=1)\n"
                                : "[cheshire] 7-point nullspace: SVD (default; CHESHIRE_QR_NULLSPACE=1 for QR)\n");
        return true; }();
    (void)announced;
    return qr;
}

void Fundamental7PSolver::solve(const Mat& x1, const Mat& x2, std::vector<robustEstimation::Mat3Model>& models) const
"""),
    (r"""        static const bool cheshireQrNullspace = ::cheshire::env::flag("CHESHIRE_QR_NULLSPACE");
        static const bool cheshireQrAnnounced = []() {  // once per process, both paths (docs/04 marker rule)
            std::fprintf(stderr, cheshireQrNullspace ? "[cheshire] 7-point nullspace: Householder QR (CHESHIRE_QR_NULLSPACE=1)\n"
                                                     : "[cheshire] 7-point nullspace: SVD (default; CHESHIRE_QR_NULLSPACE=1 for QR)\n");
            return true; }();
        (void)cheshireQrAnnounced;
""",
     "        const bool cheshireQrNullspace = cheshireQrNullspaceOn();  // cheshire (step 13a): the announcement moved out\n"),
]
# cheshireSolve4's definition goes in before Fundamental7PSphericalSolver::solve, its per-sample tail being the text of
# solve()'s own tail (from "Mat3 F1 = " to the models' emplace_back), so the two compile the same statements.
STEP13A_F7_SOLVE4_HEAD = r"""// cheshire (step 13a): see Fundamental7PSolver.hpp
bool Fundamental7PSolver::cheshireSolve4On()
{
    static const bool on = []() {
        if (cheshireQrNullspaceOn())
        {
            // announced as the lanes are, so every configuration says how its 7-point fits run (docs/04 marker rule)
            std::fprintf(stderr, "[cheshire] 7-point fits one at a time, the QR nullspace (CHESHIRE_QR_NULLSPACE=1)\n");
            return false;
        }
        return cheshireSvdLanesOn();
    }();
    return on;
}

void Fundamental7PSolver::cheshireSolve4Report() { cheshireSvdLanes::report(); }

void Fundamental7PSolver::cheshireSolve4(const Mat* const* x1s, const Mat* const* x2s, int count, std::vector<robustEstimation::Mat3Model>* modelsOut) const
{
    Mat9 A[4];
    const Mat9* pA[4];
    for (int lane = 0; lane < count; ++lane)
    {
        assert(x1s[lane]->cols() == 7 && x2s[lane]->cols() == 7);
        A[lane] = Mat::Zero(9, 9);  // solve()'s minimal case
        encodeEpipolarEquation(*x1s[lane], *x2s[lane], &A[lane]);
        pA[lane] = &A[lane];
    }
    Vec9 f1s[4], f2s[4];
    cheshireNullspace2Lanes(pA, count, f1s, f2s);
    for (int lane = 0; lane < count; ++lane)
    {
        Vec9 f1 = f1s[lane];
        Vec9 f2 = f2s[lane];
        std::vector<robustEstimation::Mat3Model>& models = modelsOut[lane];
        // solve()'s statements from here (they name doubles a to r, hence lane and count)
"""
STEP13A_F7_SOLVE4_TAIL = "    }\n}\n\n"

STEP13A_RPK = [
    ("    double logalpha0() const override { return _logalpha0; }\n    double errorVectorDimension() const override { return (_pointToLine) ? 1.0 : 2.0; }\n"
     "    Mat3 normalizer1() const override { return _N1; }\n",
     r"""    // cheshire (step 13a): fit() for up to four samples at once where the solver solves them together
    // (Fundamental7PSolver::cheshireSolve4, the same models in the same order); ACRANSAC draws samples ahead to use it
    bool cheshireFitBatchOn() const
    {
        if constexpr (requires { SolverT_::cheshireSolve4On(); })
            return SolverT_::cheshireSolve4On();
        else
            return false;
    }
    void cheshireFitBatch(const std::vector<std::size_t>* samples, int n, std::vector<ModelT_>* models) const
    {
        if constexpr (requires { SolverT_::cheshireSolve4On(); })
        {
            Mat x1[4], x2[4];  // PointFittingKernel::fit's subsets
            const Mat* p1[4];
            const Mat* p2[4];
            for (int l = 0; l < n; ++l)
            {
                x1[l] = buildSubsetMatrix(PFRansacKernel::PFKernel::_x1, samples[l]);
                x2[l] = buildSubsetMatrix(PFRansacKernel::PFKernel::_x2, samples[l]);
                p1[l] = &x1[l];
                p2[l] = &x2[l];
            }
            PFRansacKernel::PFKernel::_kernelSolver.cheshireSolve4(p1, p2, n, models);
        }
    }

    double logalpha0() const override { return _logalpha0; }
    double errorVectorDimension() const override { return (_pointToLine) ? 1.0 : 2.0; }
    Mat3 normalizer1() const override { return _N1; }
"""),
]

STEP13A_ACR = [
    (r"""    bool bACRansacMode = (precision == std::numeric_limits<double>::infinity());

    // Main estimation loop.
    for (std::size_t iter = 0; iter < nIter; ++iter)
    {
        std::vector<std::size_t> vec_sample(sizeSample);  // Sample indices
        if (bACRansacMode)
            uniformSample(randomNumberGenerator, sizeSample, vec_index, vec_sample);  // Get random sample
        else
            uniformSample(randomNumberGenerator, sizeSample, nData, vec_sample);  // Get random sample

        std::vector<typename Kernel::ModelT> vec_models;  // Up to max_models solutions
        kernel.fit(vec_sample, vec_models);
""",
     r"""    bool bACRansacMode = (precision == std::numeric_limits<double>::infinity());

    // cheshire (step 13a): with a kernel that fits several samples at once (the 7-point fundamental's, Eigen's SVD in
    // AVX2 lanes), the next iterations' samples are drawn ahead, four at a time, as those iterations would draw them,
    // and fitted together. Only the sampling mode and the pool (vec_index) change what an iteration draws; when either
    // changes, or the loop ends, with samples drawn ahead and not used, the generator is put back where the last used one
    // left it (its state before the batch, then the used draws again). Every iteration gets the sample and the models
    // it would have had, and the generator ends in the same state. CHESHIRE_ACR_SVD_LANES=0 for one at a time.
    constexpr bool cheshireBatchable = requires(const Kernel& k, const std::vector<std::size_t>* s, std::vector<typename Kernel::ModelT>* m) {
        k.cheshireFitBatchOn();
        k.cheshireFitBatch(s, 4, m);
    };
    bool cheshireBatch = false;
    if constexpr (cheshireBatchable)
        cheshireBatch = kernel.cheshireFitBatchOn();
    std::vector<std::size_t> cheshireSamples[4];
    std::vector<typename Kernel::ModelT> cheshireModels[4];
    int cheshireDrawn = 0, cheshireUsed = 0;
    bool cheshireDrawMode = false;
    std::mt19937 cheshireRngBefore;
    const auto cheshireDraw = [&](bool acMode, std::vector<std::size_t>& sample) {
        if (acMode)
            uniformSample(randomNumberGenerator, sizeSample, vec_index, sample);
        else
            uniformSample(randomNumberGenerator, sizeSample, nData, sample);
    };
    const auto cheshireRewind = [&]() {  // forget the samples drawn ahead and not used
        if (cheshireUsed < cheshireDrawn)
        {
            randomNumberGenerator = cheshireRngBefore;
            std::vector<std::size_t> again(sizeSample);
            for (int j = 0; j < cheshireUsed; ++j)
                cheshireDraw(cheshireDrawMode, again);
        }
        cheshireDrawn = cheshireUsed;
    };

    // Main estimation loop.
    for (std::size_t iter = 0; iter < nIter; ++iter)
    {
        std::vector<std::size_t> vec_sample(sizeSample);  // Sample indices
        std::vector<typename Kernel::ModelT> vec_models;  // Up to max_models solutions
        if constexpr (cheshireBatchable)
        {
            if (cheshireBatch)
            {
                if (cheshireUsed == cheshireDrawn)
                {
                    cheshireRngBefore = randomNumberGenerator;
                    cheshireDrawMode = bACRansacMode;
                    cheshireDrawn = static_cast<int>(std::min<std::size_t>(4, nIter - iter));
                    cheshireUsed = 0;
                    for (int j = 0; j < cheshireDrawn; ++j)
                    {
                        cheshireSamples[j].assign(sizeSample, 0);
                        cheshireDraw(cheshireDrawMode, cheshireSamples[j]);
                        cheshireModels[j].clear();
                    }
                    kernel.cheshireFitBatch(cheshireSamples, cheshireDrawn, cheshireModels);
                }
                vec_sample = cheshireSamples[cheshireUsed];
                vec_models = std::move(cheshireModels[cheshireUsed]);
                ++cheshireUsed;
            }
        }
        if (!cheshireBatch)
        {
        if (bACRansacMode)
            uniformSample(randomNumberGenerator, sizeSample, vec_index, vec_sample);  // Get random sample
        else
            uniformSample(randomNumberGenerator, sizeSample, nData, vec_sample);  // Get random sample

        kernel.fit(vec_sample, vec_models);
        }
"""),
    (r"""        // Early exit test -> no meaningful model found after nIterReserve*2 iterations
        if (!bACRansacMode && iter > nIterReserve * 2)
            break;
""",
     r"""        if (cheshireBatch && bACRansacMode != cheshireDrawMode)  // cheshire (step 13a): the next draws take the other mode
            cheshireRewind();

        // Early exit test -> no meaningful model found after nIterReserve*2 iterations
        if (!bACRansacMode && iter > nIterReserve * 2)
            break;
"""),
    ("                // ACRANSAC optimization: draw samples among best set of inliers so far\n                vec_index = vec_inliers;\n",
     "                // ACRANSAC optimization: draw samples among best set of inliers so far\n"
     "                if (cheshireBatch)\n"
     "                    cheshireRewind();  // cheshire (step 13a): before the pool changes\n"
     "                vec_index = vec_inliers;\n"),
    ("    if (minNFA >= 0)\n        vec_inliers.clear();\n",
     "    if (cheshireBatch)\n"
     "        cheshireRewind();  // cheshire (step 13a): the generator as the last iteration left it\n\n"
     "    if (minNFA >= 0)\n        vec_inliers.clear();\n"),
]

# the check's count where 8e reports its own (GeometricFilter.hpp's robustModelEstimation)
STEP13A_GF = [
    ("#include <aliceVision/multiview/relativePose/FundamentalError.hpp>  // cheshire: step 8e\n",
     "#include <aliceVision/multiview/relativePose/FundamentalError.hpp>  // cheshire: step 8e\n"
     "#include <aliceVision/multiview/relativePose/Fundamental7PSolver.hpp>  // cheshire: step 13a\n"),
]
# after both of 8e's reports (robustModelEstimation's two loops); the count lives in the solver's library (a Windows DLL
# has its own copy of a header's statics), so that library reports it
STEP13A_GF_REPORT = ("    multiview::relativePose::cheshireEpipolarReport();  // cheshire (step 8e): CHESHIRE_ACR_RESIDUALS_CHECK's count\n",
                     "    multiview::relativePose::Fundamental7PSolver::cheshireSolve4Report();  // cheshire (step 13a): CHESHIRE_ACR_SVD_LANES_CHECK's count\n")

# 14b: the next pair's search queued on the GPU before this pair's matches are filtered (RegionsMatcher.hpp's hook)
STEP14B_RM = [
    ("    virtual bool Match(const float f_dist_ratio, const feature::Regions& query_regions, matching::IndMatches& vec_putative_matches) = 0;\n",
     """    virtual bool Match(const float f_dist_ratio, const feature::Regions& query_regions, matching::IndMatches& vec_putative_matches) = 0;

    /// cheshire (step 14b): start the search of a later Match(..., query_regions, ...) now, where the matcher can (the GPU
    /// matcher queues it on its own stream); nothing elsewhere. Match gives the same matches either way.
    virtual void cheshirePrefetch(const feature::Regions& query_regions) { (void)query_regions; }
"""),
    ("    bool Match(const float f_dist_ratio, const feature::Regions& queryregions_, matching::IndMatches& vec_putative_matches)\n",
     """    void cheshirePrefetch(const feature::Regions& queryregions_) override  // cheshire (step 14b)
    {
        if constexpr (requires(ArrayMatcherT& m, const Scalar* q) { m.cheshirePrefetch(q, 1); })
            matcher_.cheshirePrefetch(reinterpret_cast<const Scalar*>(queryregions_.DescriptorRawData()), static_cast<int>(queryregions_.RegionCount()));
        else
            (void)queryregions_;
    }

    bool Match(const float f_dist_ratio, const feature::Regions& queryregions_, matching::IndMatches& vec_putative_matches)
"""),
    ("    bool Match(float distRatio, const feature::Regions& queryRegions, matching::IndMatches& matches) const;\n",
     """    bool Match(float distRatio, const feature::Regions& queryRegions, matching::IndMatches& matches) const;

    /// cheshire (step 14b): IRegionsMatcher::cheshirePrefetch on this database's matcher
    void cheshirePrefetch(const feature::Regions& queryRegions) const
    {
        if (_regionsMatcher && queryRegions.RegionCount() != 0)
            _regionsMatcher->cheshirePrefetch(queryRegions);
    }
"""),
]

# 15a (0.4.4 packaging): GPU SIFT only where the PopSIFT library loaded in the process carries a code object for the card
STEP15A_PS_HPP = [
    ("    ~ImageDescriber_SIFT_popSIFT() override;\n",
     """    ~ImageDescriber_SIFT_popSIFT() override;

    /**
     * @brief cheshire (step 15a): whether the PopSIFT library loaded in this process carries a code object for device 0,
     * read from the library's own bytes (an AMD build; true elsewhere, and when the library cannot be found). A card
     * without one would fail on PopSIFT's own threads, where nothing can catch it: ImageDescriber_SIFT takes CPU SIFT.
     */
    static bool cheshireUsable();
"""),
]
STEP15A_PS_CPP = [
    ("#include <numeric>\n",
     """#include <numeric>
#include <fstream>   // cheshire: step 15a
#include <initializer_list>
#include <iterator>
#include <string>
#if defined(__HIP_PLATFORM_AMD__)
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOGDI
#define NOGDI  // wingdi.h's ERROR macro
#endif
#include <windows.h>
#endif
#endif
"""),
    ("ImageDescriber_SIFT_popSIFT::ImageDescriber_SIFT_popSIFT(const SiftParams& params, bool isOriented)\n",
     """// cheshire (step 15a): see the header. The device's own name counts, or the generic target of its family (a PopSIFT
// with apply_popsift_patch.py 3f runs from one, docs/16), each followed by a character that cannot continue it. The
// families are LLVM's generic targets; a chip newer than this list matches its family by the name's prefix, and one
// outside every family needs its own name. CHESHIRE_POPSIFT_ARCH_TEST names another device, to exercise the fallback
// on a card that has its code object.
static std::string cheshireGenericOf(const std::string& arch)
{
    const auto in = [&](std::initializer_list<const char*> names) {
        for (const char* n : names)
            if (arch == n)
                return true;
        return false;
    };
    const auto starts = [&](const char* p) { return arch.size() == 7 && arch.compare(0, 6, p) == 0; };  // gfxNNNN
    if (in({"gfx900", "gfx902", "gfx904", "gfx906", "gfx909", "gfx90c"}))
        return "gfx9-generic";
    if (starts("gfx101"))
        return "gfx10-1-generic";
    if (starts("gfx103"))
        return "gfx10-3-generic";
    if (starts("gfx110") || starts("gfx115"))
        return "gfx11-generic";
    if (starts("gfx120"))
        return "gfx12-generic";
    if (starts("gfx125"))
        return "gfx12-5-generic";
    return {};
}

bool ImageDescriber_SIFT_popSIFT::cheshireUsable()
{
    static const bool usable = []() {
#if defined(__HIP_PLATFORM_AMD__)
        std::string arch = ::cheshire::env::text("CHESHIRE_POPSIFT_ARCH_TEST");
        if (arch.empty())
        {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess)
                return true;  // upstream's own checks decide
            arch = prop.gcnArchName;
        }
        arch = arch.substr(0, arch.find(':'));  // gfx1201:sramecc-:xnack- -> gfx1201
        std::string path;
#if defined(_WIN32)
        if (HMODULE mod = GetModuleHandleA("popsift.dll"))
        {
            char buf[MAX_PATH * 2];
            const DWORD n = GetModuleFileNameA(mod, buf, DWORD(sizeof buf));
            if (n > 0 && n < sizeof buf)
                path.assign(buf, n);
        }
#else
        {
            std::ifstream maps("/proc/self/maps");
            std::string line;
            while (path.empty() && std::getline(maps, line))
            {
                const std::size_t at = line.find('/');
                if (at != std::string::npos && line.find("libpopsift", at) != std::string::npos)
                    path = line.substr(at);
            }
        }
#endif
        if (path.empty())
        {
            ALICEVISION_LOG_WARNING("cheshire: GPU SIFT: the PopSIFT library was not found in the process, its code objects not checked");
            return true;
        }
        std::ifstream f(path, std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const auto carries = [&](const std::string& target) {
            const std::string want = "amdhsa--" + target;
            for (std::size_t at = bytes.find(want); at != std::string::npos; at = bytes.find(want, at + 1))
            {
                const std::size_t end = at + want.size();
                const char c = end < bytes.size() ? bytes[end] : '\\0';
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || c == '-'))
                    return true;
            }
            return false;
        };
        if (carries(arch))
        {
            ALICEVISION_LOG_INFO("cheshire: GPU SIFT: PopSIFT carries code for " << arch << " (the CPU path where a card has none)");
            return true;
        }
        const std::string generic = cheshireGenericOf(arch);
        if (!generic.empty() && carries(generic))
        {
            ALICEVISION_LOG_INFO("cheshire: GPU SIFT: PopSIFT carries code for " << arch << ", its family's " << generic
                                 << " (the CPU path where a card has none)");
            return true;
        }
        ALICEVISION_LOG_WARNING("cheshire: GPU SIFT: PopSIFT (" << path << ") carries no code for this card (" << arch
                                << "): CPU SIFT instead. A PopSIFT built for " << arch << " would run on the GPU.");
        return false;
#else
        return true;
#endif
    }();
    return usable;
}

ImageDescriber_SIFT_popSIFT::ImageDescriber_SIFT_popSIFT(const SiftParams& params, bool isOriented)
"""),
]
# 16a (after 0.4.5): CPU SIFT's keypoints in the order one thread would add them. The descriptor loop pushes each
# keypoint's features from an OpenMP critical section, so the order (and, through the unstable sort by scale that
# follows, the order of ties and so which features the cap keeps) is the order the threads finish: three runs of the 41
# views gave three digests. Each keypoint now fills a slot of its own, and the slots are appended in loop order after the
# loop: upstream's single-threaded output, every run. CHESHIRE_SIFT_SORT=0 (the GPU path's 5c switch) keeps upstream's
# arrival order.
STEP16A_SIFT_CPP = [
    ("""#pragma omp parallel for
        for (int ii = 0; ii < static_cast<int>(filteredKeypointsIndex.size()); ++ii)
        {
            const int i = filteredKeypointsIndex[ii];
""",
     """        // cheshire (step 16a): each keypoint's features in a slot of its own, appended in loop order after the loop
        static const bool cheshireSiftOrder = []() {
            const bool on = ::cheshire::env::flag("CHESHIRE_SIFT_SORT", true);
            if (on)
                ALICEVISION_LOG_INFO("cheshire: CPU SIFT keypoints in the order one thread adds them (CHESHIRE_SIFT_SORT=0 for arrival order)");
            else
                ALICEVISION_LOG_INFO("cheshire: CPU SIFT keypoints in arrival order (CHESHIRE_SIFT_SORT=0)");
            return on;
        }();
        struct CheshireSiftSlot
        {
            std::vector<Descriptor<T, 128>> descriptors;
            std::vector<PointFeature> features;
            std::vector<float> peaks;
        };
        std::vector<CheshireSiftSlot> cheshireSlots(cheshireSiftOrder ? filteredKeypointsIndex.size() : 0);

#pragma omp parallel for
        for (int ii = 0; ii < static_cast<int>(filteredKeypointsIndex.size()); ++ii)
        {
            const int i = filteredKeypointsIndex[ii];
"""),
    ("""                vl_sift_calc_keypoint_descriptor(filt, &vlFeatDescriptor[0], keys + i, angles[q]);
                convertSIFT<T>(&vlFeatDescriptor[0], descriptor, params._rootSift);

#pragma omp critical
                {
                    regionsCasted->Descriptors().push_back(descriptor);
                    regionsCasted->Features().push_back(fp);
                    featuresPeakValue.push_back(keys[i].peak_value);
                }
            }
        }
""",
     """                vl_sift_calc_keypoint_descriptor(filt, &vlFeatDescriptor[0], keys + i, angles[q]);
                convertSIFT<T>(&vlFeatDescriptor[0], descriptor, params._rootSift);

                if (cheshireSiftOrder)
                {
                    CheshireSiftSlot& slot = cheshireSlots[ii];
                    slot.descriptors.push_back(descriptor);
                    slot.features.push_back(fp);
                    slot.peaks.push_back(keys[i].peak_value);
                }
                else
                {
#pragma omp critical
                    {
                        regionsCasted->Descriptors().push_back(descriptor);
                        regionsCasted->Features().push_back(fp);
                        featuresPeakValue.push_back(keys[i].peak_value);
                    }
                }
            }
        }
        for (const CheshireSiftSlot& slot : cheshireSlots)  // empty unless cheshireSiftOrder
        {
            for (std::size_t k = 0; k < slot.features.size(); ++k)
            {
                regionsCasted->Descriptors().push_back(slot.descriptors[k]);
                regionsCasted->Features().push_back(slot.features[k]);
                featuresPeakValue.push_back(slot.peaks[k]);
            }
        }
"""),
]

# 16b (after 0.4.5): the CPU matcher's kd-trees from AliceVision's random_seed on every FLANN. ArrayMatcher_kdtreeFlann
# sets the index's "random_seed" to 1, and AliceVision's FLANN fork (the Linux superbuild) shuffles each randomized tree
# from it, so the Linux CPU matcher repeats. Stock FLANN 1.9.2 (vcpkg, the Windows deps) ignores the parameter and
# shuffles each tree from a std::random_device, so on Windows `ANN_L2` (CHESHIRE_GPU_MATCHER=0, the cpufallback gate run,
# a machine without a supported GPU, and Meshroom's own Windows build) built different trees and found different
# matches on every run. For a FLANN that does not read the seed, matching/CMakeLists.txt writes a copy of its
# kd-tree index under another name (no clash with the original) with the fork's two lines, and the matcher builds that.
# CHESHIRE_FLANN_SEED=0 builds this FLANN's own index. A FLANN that reads the seed is left alone.
STEP16B_CMAKE = r"""# cheshire (step 16b): the CPU matcher's kd-trees from random_seed. AliceVision's FLANN fork seeds each tree's shuffle
# from the index's "random_seed" (1, ArrayMatcher_kdtreeFlann.hpp); stock FLANN shuffles from a std::random_device.
# For a stock FLANN, a copy of its kd-tree index under another name, with the fork's seeded shuffle.
set(_cheshireFlannDirs ${FLANN_INCLUDE_DIRS} ${FLANN_INCLUDE_DIR})
if (TARGET flann::flann_cpp)
    get_target_property(_cheshireFlannInc flann::flann_cpp INTERFACE_INCLUDE_DIRECTORIES)
    if (_cheshireFlannInc)
        list(APPEND _cheshireFlannDirs ${_cheshireFlannInc})
    endif()
endif()
set(_cheshireKdtree "")
foreach (_d ${_cheshireFlannDirs})
    if (NOT _cheshireKdtree AND EXISTS "${_d}/flann/algorithms/kdtree_index.h")
        set(_cheshireKdtree "${_d}/flann/algorithms/kdtree_index.h")
    endif()
endforeach()
if (NOT _cheshireKdtree)
    message(WARNING "cheshire (16b): FLANN's kdtree_index.h not found; the CPU matcher keeps FLANN's own index")
else()
    file(READ "${_cheshireKdtree}" _t)
    string(REPLACE "\r\n" "\n" _t "${_t}")
    string(FIND "${_t}" "\"random_seed\"" _cheshireReadsSeed)
    if (NOT _cheshireReadsSeed EQUAL -1)
        target_compile_definitions(aliceVision_matching PUBLIC $<BUILD_INTERFACE:CHESHIRE_FLANN_SEEDED_NATIVE=1>)
        message(STATUS "cheshire (16b): FLANN shuffles its kd-trees from random_seed (${_cheshireKdtree})")
    else()
        set(_unseeded "            std::random_device rd;\n            std::mt19937 g(rd());\n")
        set(_loop "        tree_roots_.resize(trees_);\n")
        string(FIND "${_t}" "${_unseeded}" _a)
        string(FIND "${_t}" "${_loop}" _b)
        if (_a EQUAL -1 OR _b EQUAL -1)
            message(WARNING "cheshire (16b): FLANN's kd-tree build is not the one 16b knows (${_cheshireKdtree}); the CPU matcher keeps it")
        else()
            string(REPLACE "${_unseeded}" "" _t "${_t}")
            string(REPLACE "${_loop}" "        auto seed = get_param(index_params_, \"random_seed\", 0);\n        std::mt19937 g(seed);\n\n${_loop}" _t "${_t}")
            string(REPLACE "KDTreeIndex" "CheshireSeededKDTreeIndex" _t "${_t}")  # KDTreeIndexParams too: no redefinition
            string(REPLACE "FLANN_KDTREE_INDEX_H_" "CHESHIRE_SEEDED_KDTREE_INDEX_H_" _t "${_t}")
            set(_t "// Generated by matching/CMakeLists.txt (cheshire step 16b) from ${_cheshireKdtree}:\n// FLANN's KDTreeIndex renamed, each tree's shuffle seeded from random_seed as in AliceVision's FLANN fork.\n${_t}")
            set(_out "${CMAKE_CURRENT_BINARY_DIR}/cheshire16b/cheshire_seeded_kdtree_index.h")
            set(_old "")
            if (EXISTS "${_out}")
                file(READ "${_out}" _old)
            endif()
            if (NOT _old STREQUAL _t)
                file(WRITE "${_out}" "${_t}")
            endif()
            target_include_directories(aliceVision_matching PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/cheshire16b>)
            target_compile_definitions(aliceVision_matching PUBLIC $<BUILD_INTERFACE:CHESHIRE_FLANN_SEEDED_COPY=1>)
            message(STATUS "cheshire (16b): FLANN shuffles its kd-trees from std::random_device; the CPU matcher builds a seeded copy (${_out})")
        endif()
    endif()
endif()

"""
STEP16B_HPP = [
    ("#include <flann/flann.hpp>\n",
     """#include <flann/flann.hpp>
// cheshire (step 16b): the kd-trees from random_seed on a FLANN that ignores it (matching/CMakeLists.txt)
#if defined(CHESHIRE_FLANN_SEEDED_COPY)
#include <cheshire_seeded_kdtree_index.h>
#endif
#if defined(CHESHIRE_FLANN_SEEDED_COPY) || defined(CHESHIRE_FLANN_SEEDED_NATIVE)
#include <aliceVision/system/Logger.hpp>
#endif
"""),
    ("namespace aliceVision {\nnamespace matching {\n",
     """namespace aliceVision {
namespace matching {

#if defined(CHESHIRE_FLANN_SEEDED_COPY) || defined(CHESHIRE_FLANN_SEEDED_NATIVE)
// cheshire (step 16b): whether the kd-trees are shuffled from random_seed; announced once per process
inline bool cheshireFlannSeeded()
{
    static const bool on = []() {
#if defined(CHESHIRE_FLANN_SEEDED_COPY)
        const bool v = ::cheshire::env::flag("CHESHIRE_FLANN_SEED", true);
        if (v)
            ALICEVISION_LOG_INFO("cheshire: CPU matcher kd-trees shuffled from random_seed, as AliceVision's FLANN does (CHESHIRE_FLANN_SEED=0 for this FLANN's random_device)");
        else
            ALICEVISION_LOG_INFO("cheshire: CPU matcher kd-trees shuffled from this FLANN's random_device (CHESHIRE_FLANN_SEED=0)");
        return v;
#else
        ALICEVISION_LOG_INFO("cheshire: CPU matcher kd-trees shuffled from random_seed by this FLANN");
        return true;
#endif
    }();
    return on;
}
#endif
"""),
    ("        _index.reset(new flann::Index<Metric>(*_datasetM, params));\n",
     """#if defined(CHESHIRE_FLANN_SEEDED_COPY)
        // cheshire (step 16b): the seeded copy, or this FLANN's own index (what flann::Index builds for these params)
        if (cheshireFlannSeeded())
            _index.reset(new flann::CheshireSeededKDTreeIndex<Metric>(*_datasetM, params));
        else
            _index.reset(new flann::KDTreeIndex<Metric>(*_datasetM, params));
#else
#if defined(CHESHIRE_FLANN_SEEDED_NATIVE)
        cheshireFlannSeeded();
#endif
        _index.reset(new flann::Index<Metric>(*_datasetM, params));
#endif
"""),
    ("    std::unique_ptr<flann::Index<Metric>> _index;\n",
     """#if defined(CHESHIRE_FLANN_SEEDED_COPY)
    std::unique_ptr<flann::NNIndex<Metric>> _index;  // cheshire (step 16b): either kd-tree index
#else
    std::unique_ptr<flann::Index<Metric>> _index;
#endif
"""),
]

STEP15A_SIFT_HPP = [
    ("        if (useCuda)\n        {\n            _imageDescriberImpl.release();  // release first to ensure that we don't create the new ImageDescriber before destroying the previous one\n            _imageDescriberImpl.reset(new ImageDescriber_SIFT_popSIFT(_params, _isOriented));\n",
     "        if (useCuda && ImageDescriber_SIFT_popSIFT::cheshireUsable())  // cheshire (step 15a): the card has PopSIFT code\n        {\n            _imageDescriberImpl.release();  // release first to ensure that we don't create the new ImageDescriber before destroying the previous one\n            _imageDescriberImpl.reset(new ImageDescriber_SIFT_popSIFT(_params, _isOriented));\n"),
]

STEP12A_DC_CPP = [
    ("#include <aliceVision/system/Logger.hpp>\n", "#include <aliceVision/system/Logger.hpp>\n#include <mutex>  // cheshire: step 12a\n#include <vector>\n"),
    ("        mipmaps.push_back(std::make_unique<DeviceMipmapImage>());\n    }\n}\n",
     r"""        mipmaps.push_back(std::make_unique<DeviceMipmapImage>());
    }
    // cheshire (step 12a): announced once
    static std::once_flag cheshireUploadAnnounced;
    std::call_once(cheshireUploadAnnounced, [] {
#ifdef CHESHIRE_HIP
        if (cheshireUploadStreamOn())
            ALICEVISION_LOG_INFO("cheshire: depth map image uploads on a stream of their own, each cache slot refilled in place "
                                 "(CHESHIRE_DEPTHMAP_UPLOAD_STREAM=0 for upstream's)");
        else
            ALICEVISION_LOG_INFO("cheshire: depth map image uploads as upstream (CHESHIRE_DEPTHMAP_UPLOAD_STREAM=0)");
#else
        ALICEVISION_LOG_INFO("cheshire: depth map image uploads as upstream (CUDA)");
#endif
    });
}

#ifdef CHESHIRE_HIP
DeviceCache::SingleDeviceCache::CheshireUpload::~CheshireUpload()
{
    if (stream != nullptr)
    {
        CHECK_CUDA_RETURN_ERROR_NOEXCEPT(cudaStreamSynchronize(stream));
        CHECK_CUDA_RETURN_ERROR_NOEXCEPT(cudaStreamDestroy(stream));
    }
}
#endif
"""),
    ("        const int s = mp.getProcessDownscale();\n        auto down_dmpPtr = ",
     "        const int s = mp.getProcessDownscale();\n"
     "        if (cheshireRefillSlot(currentDeviceCache, deviceMipmapId, *img, s, minDownscale, maxDownscale))  // cheshire (step 12a)\n"
     "            return;\n"
     "        auto down_dmpPtr = "),
    ("void DeviceCache::addMipmapImage(int camId,\n",
     r"""#ifdef CHESHIRE_HIP
// cheshire (step 12a): a slot that already holds an image of this size is refilled in place, on the uploads' own stream: the
// full-resolution floats copied into a kept buffer, the same downscale kernel into a kept buffer (cheshireDownscale.cu,
// step 6m's device-input form), then the slot's colour conversion and level builds into its kept array, texture and
// level textures. Upstream allocated the image and the array, built each level through a texture made and destroyed for
// it, freed it all, and waited for the whole device between steps; on HIP a free and a texture's teardown wait for the
// device too. The same kernels on the same data: the same levels. A slot's first image gets its array, texture and level
// textures first (DeviceMipmapImage::cheshireAllocate, an allocation without a wait). False (nothing done) for a new size,
// CHESHIRE_DEPTHMAP_DEVICE_DOWNSCALE_CHECK=1 and CHESHIRE_DEPTHMAP_UPLOAD_STREAM=0, which take upstream's path.
bool DeviceCache::cheshireRefillSlot(SingleDeviceCache& dc, int slotId, const image::Image<image::RGBAfColor>& img, int s, int minDownscale,
                                     int maxDownscale)
{
    DeviceMipmapImage& slot = *(dc.mipmaps.at(slotId));
    const std::size_t dw = img.width() / s, dh = img.height() / s;
    static const bool downscaleCheck = ::cheshire::env::flag("CHESHIRE_DEPTHMAP_DEVICE_DOWNSCALE_CHECK");
    if (!cheshireUploadStreamOn() || downscaleCheck || !slot.cheshireCanTake(dw, dh, minDownscale, maxDownscale))
        return false;
    slot.cheshireAllocate(dw, dh, minDownscale, maxDownscale);  // a slot's first image
    if (!slot.cheshireCanRefill(dw, dh, minDownscale, maxDownscale))
        ALICEVISION_THROW_ERROR("cheshire: a device cache slot could not be allocated for its refill");
    auto& up = dc.cheshireUpload;
    if (up.stream == nullptr)
        CHECK_CUDA_RETURN_ERROR(hipStreamCreateWithFlags(&up.stream, hipStreamNonBlocking));
    const CudaSize<2> fullSize(img.width(), img.height()), downSize(dw, dh);
    if (!up.fullRes || up.fullRes->getSize() != fullSize)
        up.fullRes = std::make_unique<CudaDeviceMemoryPitched<float4, 2>>(fullSize);
    if (!up.down || up.down->getSize() != downSize)
        up.down = std::make_unique<CudaDeviceMemoryPitched<CudaRGBA, 2>>(downSize);
    const unsigned int levels = slot.cheshireLevels();
    up.levels.resize(levels - 1);
    std::vector<CudaDeviceMemoryPitched<CudaRGBA, 2>*> levelBuf(levels - 1);
    std::size_t lw = dw, lh = dh;
    for (unsigned int l = 1; l < levels; ++l)
    {
        lw /= 2;
        lh /= 2;
        auto& b = up.levels[l - 1];
        if (!b || b->getSize() != CudaSize<2>(lw, lh))
            b = std::make_unique<CudaDeviceMemoryPitched<CudaRGBA, 2>>(CudaSize<2>(lw, lh));
        levelBuf[l - 1] = b.get();
    }
    const std::size_t rowBytes = std::size_t(img.width()) * 4 * sizeof(float);
    CHECK_CUDA_RETURN_ERROR(cudaMemcpy2DAsync(up.fullRes->getBuffer(), up.fullRes->getPitch(), img.data(), rowBytes, rowBytes, img.height(),
                                              cudaMemcpyHostToDevice, up.stream));
    cuda_cheshireDownscaleDeviceToCudaRGBA(up.fullRes->getBuffer(), up.fullRes->getPitch(), int(img.width()), int(img.height()), *up.down, up.stream);
    slot.cheshireRefill(*up.down, up.stream, levelBuf.data());
    CHECK_CUDA_RETURN_ERROR(cudaStreamSynchronize(up.stream));
    return true;
}
#endif

void DeviceCache::addMipmapImage(int camId,
"""),
]

# 17a (after 0.4.6): the GPUs DepthMap runs on. Upstream runs its n-th GPU thread on device n of every device the
# runtime lists, so Meshroom's nbGPUs 0 put an APU's integrated GPU to work beside the discrete card (issue #8: an RX
# 7900 XTX beside a HawkPoint gfx1103, whose scheduler hung). utils.cpp gains cheshireDepthMapDevices(): every device on
# CUDA, as upstream; on HIP the integrated ones are left out beside a discrete one unless CHESHIRE_DEPTHMAP_IGPU=1
# (hip/compat/include/cheshire/device_choice.h, tested by hip/tests/device_choice), and it logs each device's fate.
# computeOnMultiGPUs runs thread n on the n-th device of that list.
STEP17A_UTILS_HPP = [
    ("#pragma once\n\n// Macros for checking cuda errors\n",
     "#pragma once\n\n#include <vector>  // cheshire (step 17a)\n\n// Macros for checking cuda errors\n"),
    ("int listCudaDevices();\n",
     "int listCudaDevices();\n"
     "\n"
     "/**\n"
     " * @brief cheshire (step 17a): the devices DepthMap runs on, in order; computeOnMultiGPUs runs its n-th GPU thread\n"
     " *        on the n-th. CUDA builds: every device, as upstream. HIP builds: an integrated GPU beside a discrete one is\n"
     " *        left out unless CHESHIRE_DEPTHMAP_IGPU=1 (cheshire/device_choice.h). Logs each device's fate.\n"
     " * @return the device ids\n"
     " */\n"
     "std::vector<int> cheshireDepthMapDevices();\n"),
]
STEP17A_UTILS_CPP = [
    ("#include <cuda_runtime.h>\n",
     "#include <cuda_runtime.h>\n"
     "\n"
     "#ifdef CHESHIRE_HIP\n"
     "#include <aliceVision/depthMap/cuda/hip/cheshire/device_choice.h>  // cheshire (step 17a)\n"
     "#endif\n"
     "\n"
     "#include <algorithm>\n"
     "#include <string>\n"),
    ("int getCudaDeviceId()\n",
     """// cheshire (step 17a): the devices DepthMap runs on (utils.hpp). Every device, as upstream, but on HIP an integrated
// GPU beside a discrete one is left out unless CHESHIRE_DEPTHMAP_IGPU=1: Meshroom's nbGPUs 0 gave an APU's iGPU tiles
// beside an RX 7900 XTX and hung it (issue #8), and no APU is validated here. A machine with only integrated GPUs keeps
// them all.
std::vector<int> cheshireDepthMapDevices()
{
    const int nbDevices = listCudaDevices();
    std::vector<int> devices;
#ifdef CHESHIRE_HIP
    std::vector<bool> integrated(std::max(nbDevices, 0), false);
    std::vector<std::string> names(integrated.size());
    for (int i = 0; i < nbDevices; ++i)
    {
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess)
            continue;
        const std::string arch = cheshire::baseArchName(p.gcnArchName);
        integrated[i] = p.integrated != 0 || cheshire::isIntegratedArch(arch);
        names[i] = std::string(p.name) + ", " + arch + (integrated[i] ? ", integrated" : "");
    }
    devices = cheshire::chooseDevices(integrated, cheshire::env::flag("CHESHIRE_DEPTHMAP_IGPU", false));
    for (int i = 0; i < nbDevices; ++i)
    {
        if (std::find(devices.begin(), devices.end(), i) != devices.end())
            ALICEVISION_LOG_INFO("cheshire: DepthMap uses GPU device " << i << " (" << names[i] << ")");
        else
            ALICEVISION_LOG_INFO("cheshire: DepthMap leaves out GPU device " << i << " (" << names[i]
                                 << "): an integrated GPU beside a discrete one; CHESHIRE_DEPTHMAP_IGPU=1 uses it too");
    }
#else
    for (int i = 0; i < nbDevices; ++i)
        devices.push_back(i);
#endif
    return devices;
}

int getCudaDeviceId()
"""),
]
STEP17A_MULTI = [
    ("    const int nbGPUDevices = listCudaDevices();\n",
     "    // cheshire (step 17a): the devices to run on (utils.cpp); GPU thread n runs on cheshireDevices[n], not on device n\n"
     "    const std::vector<int> cheshireDevices = cheshireDepthMapDevices();\n"
     "    const int nbGPUDevices = static_cast<int>(cheshireDevices.size());\n"),
    ("        const int cudaDeviceId = 0;\n",
     "        const int cudaDeviceId = cheshireDevices.at(0);  // cheshire (step 17a)\n"),
    ('            ALICEVISION_LOG_INFO("CPU thread " << cpuThreadId << " (of " << nbThreads << ") uses CUDA device: " << cudaDeviceId);\n',
     '            // cheshire (step 17a): cudaDeviceId below is the thread\'s slot; its device is cheshireDevices[cudaDeviceId]\n'
     '            ALICEVISION_LOG_INFO("CPU thread " << cpuThreadId << " (of " << nbThreads << ") uses CUDA device: " << cheshireDevices[cudaDeviceId]);\n'),
    ("            gpujob.compute(cudaDeviceId, subcams);\n",
     "            gpujob.compute(cheshireDevices[cudaDeviceId], subcams);  // cheshire (step 17a)\n"),
]


def patch(path: Path, anchor: str, new: str, *, after: bool = True, once_marker: str = MARK) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        return  # already applied (exact block present)
    if anchor not in text:
        sys.exit(f"anchor not found in {path}:\n{anchor}")
    text = text.replace(anchor, (anchor + new) if after else (new + anchor), 1)
    path.write_text(text, encoding="utf-8", newline="\n")


TRACKED = [
    "src/aliceVision/feature/PointFeature.hpp",
    "src/aliceVision/track/TracksBuilder.cpp",
    "src/aliceVision/matchingImageCollection/GeometricFilter.hpp",
    "src/cmake/config.hpp.in",
    "CMakeLists.txt",
    "src/CMakeLists.txt",
    "src/aliceVision/depthMap/CMakeLists.txt",
    "src/aliceVision/mvsData/ROI.hpp",
    "src/aliceVision/depthMap/BufPtr.hpp",
    "src/aliceVision/sfm/pipeline/expanding/DistanceWeighting.cpp",
    "src/aliceVision/depthMap/cuda/host/memory.hpp",
    "src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolume.cu",
    "src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolumeKernels.cuh",
    "src/aliceVision/depthMap/cuda/imageProcessing/deviceMipmappedArray.cu",
    "src/aliceVision/depthMap/Sgm.cpp",
    "src/aliceVision/depthMap/Refine.cpp",
    "src/aliceVision/mvsUtils/ImagesCache.hpp",
    "src/aliceVision/mvsUtils/ImagesCache.cpp",
    "src/aliceVision/depthMap/DepthMapEstimator.cpp",
    "src/aliceVision/depthMap/cuda/host/DeviceCache.hpp",
    "src/aliceVision/depthMap/cuda/host/DeviceCache.cpp",
    "src/software/pipeline/main_depthMapEstimation.cpp",
    "src/aliceVision/image/io.cpp",
    "src/aliceVision/image/CMakeLists.txt",
    "src/aliceVision/mvsUtils/fileIO.cpp",
    "src/aliceVision/depthMap/cuda/host/DeviceMipmapImage.cpp",
    "src/aliceVision/depthMap/cuda/host/DeviceMipmapImage.hpp",
    "src/aliceVision/mvsUtils/fileIO.hpp",
    "meshroom/aliceVision/DepthMap.py",
    "src/aliceVision/matching/RegionsMatcher.cpp",
    "src/aliceVision/matching/RegionsMatcher.hpp",  # 14b
    "src/aliceVision/matching/CMakeLists.txt",
    "src/software/pipeline/main_featureMatching.cpp",
    "src/aliceVision/fuseCut/Fuser.cpp",
    "src/aliceVision/fuseCut/CMakeLists.txt",
    "src/software/pipeline/main_depthMapFiltering.cpp",
    "src/aliceVision/fuseCut/GraphFiller.cpp",
    "src/aliceVision/mesh/Texturing.cpp",
    "src/aliceVision/mesh/CMakeLists.txt",
    "src/software/pipeline/main_texturing.cpp",
    "src/aliceVision/fuseCut/Tetrahedralization.cpp",
    "src/aliceVision/fuseCut/PointCloud.cpp",
    "src/aliceVision/feature/CMakeLists.txt",
    "src/aliceVision/fuseCut/Mesher.cpp",
    "src/aliceVision/mesh/Mesh.cpp",
    "src/aliceVision/mesh/MeshClean.cpp",
    "src/aliceVision/fuseCut/Kdtree.hpp",
    "src/aliceVision/fuseCut/GraphFiller.hpp",
    "src/software/pipeline/main_prepareDenseScene.cpp",
    "src/software/pipeline/main_meshing.cpp",
    "src/software/pipeline/main_imageMatching.cpp",
    "src/aliceVision/mesh/UVAtlas.hpp",
    "src/aliceVision/mesh/UVAtlas.cpp",
    "src/aliceVision/robustEstimation/ACRansac.hpp",
    "src/aliceVision/multiview/RelativePoseKernel.hpp",
    "src/aliceVision/multiview/relativePose/FundamentalError.hpp",
    "src/aliceVision/image/imageAlgo.hpp",
    "src/aliceVision/image/imageAlgo.cpp",
    "src/aliceVision/numeric/algebra.hpp",
    "src/aliceVision/multiview/relativePose/Fundamental7PSolver.cpp",
    "src/aliceVision/multiview/relativePose/Fundamental7PSolver.hpp",  # 13a
    "src/aliceVision/sfm/bundle/BundleAdjustmentCeres.cpp",
    "src/aliceVision/sfm/bundle/BundleAdjustmentCeres.hpp",
    "src/aliceVision/sfm/CMakeLists.txt",  # step 7f
    "src/aliceVision/sfm/pipeline/ReconstructionEngine.hpp",
    "src/aliceVision/sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.cpp",
    "src/aliceVision/sfm/bundle/costfunctions/intrinsicsProject.hpp",
    "src/aliceVision/sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.hpp",
    # Patched by 5c (SIFT keypoint sort) and 5h (undistortion map) but missing here until 2026-09-25:
    # their steps skip a file that already carries the patch, so a changed snippet never reached a
    # tree patched before it. Found by step 6q, which saw the old CHESHIRE_* reads still in them.
    "src/aliceVision/feature/sift/ImageDescriber_SIFT_popSIFT.cpp",
    "src/aliceVision/feature/sift/ImageDescriber_SIFT_popSIFT.hpp",  # 15a
    "src/aliceVision/feature/sift/ImageDescriber_SIFT.hpp",  # 15a
    "src/aliceVision/feature/sift/SIFT.cpp",  # 16a
    "src/aliceVision/matching/ArrayMatcher_kdtreeFlann.hpp",  # 16b
    "src/aliceVision/camera/cameraUndistortImage.hpp",
    "src/software/pipeline/main_incrementalSfM.cpp",  # 5k's CHESHIRE_SFM_PENDING_BA switch; same gap
    "src/aliceVision/sfm/LocalBundleAdjustmentGraph.cpp",  # 5k, same gap
    "src/aliceVision/fuseCut/MaxFlow_AdjList.hpp",  # 6p, same gap
    "src/aliceVision/sfmData/colorize.cpp",  # 7i
    "src/aliceVision/robustEstimation/NACRansac.hpp",  # 9a
    "src/aliceVision/sfm/pipeline/expanding/ExpansionProcess.cpp",  # 9a
    "src/software/pipeline/main_relativePoseEstimating.cpp",  # 9a
    "src/aliceVision/sfm/pipeline/expanding/ExpansionChunk.cpp",  # 9b
    "src/aliceVision/sfm/pipeline/expanding/SfmTriangulation.cpp",  # 9c
    "src/aliceVision/sfm/pipeline/expanding/SfmTriangulation.hpp",  # 9c
    "src/software/utils/main_exportImages.cpp",  # 9d
    "src/aliceVision/dataio/json.hpp",  # 9e
    "src/aliceVision/track/trackIO.cpp",  # 9h
    "src/aliceVision/multiview/relativePose/Essential5PSolver.cpp",  # 9j
    "src/software/pipeline/main_sfmBootstrapping.cpp",  # 9l
    "src/aliceVision/feature/Descriptor.hpp",  # 10b
    "src/aliceVision/sfm/pipeline/regionsIO.cpp",  # 10b
    "src/aliceVision/track/trackIO.hpp",  # 10c
    "src/software/pipeline/main_tracksBuilding.cpp",  # 10c
    "src/aliceVision/sfm/sfmStatistics.cpp",  # 10d
    "src/aliceVision/sfm/sfmFilters.cpp",  # 10d
    "src/aliceVision/mvsUtils/MultiViewParams.hpp",  # 10e
    "src/aliceVision/mvsUtils/MultiViewParams.cpp",  # 10e, 10f
    "src/aliceVision/depthMap/Tile.hpp",  # 10h
    "src/aliceVision/depthMap/DepthMapEstimator.hpp",  # 10h
    "src/aliceVision/depthMap/SgmDepthList.cpp",  # 10h
    "src/aliceVision/sfm/pipeline/expanding/ExpansionPolicyLegacy.cpp",  # 10i
    "src/aliceVision/depthMap/Sgm.hpp",  # 10j
    "src/aliceVision/depthMap/cuda/planeSweeping/deviceDepthSimilarityMap.cu",  # 10j
    "src/aliceVision/depthMap/cuda/device/color.cuh",  # 11a
    "src/aliceVision/depthMap/cuda/device/matrix.cuh",  # 11b
    "src/aliceVision/depthMap/cuda/device/Patch.cuh",  # 11b
    "src/aliceVision/depthMap/cuda/imageProcessing/deviceMipmappedArray.hpp",  # 12a
    "src/aliceVision/depthMap/cuda/host/LRUCache.hpp",  # 12b
    "src/aliceVision/depthMap/cuda/host/utils.hpp",  # 17a
    "src/aliceVision/depthMap/cuda/host/utils.cpp",  # 17a
    "src/aliceVision/depthMap/computeOnMultiGPUs.cpp",  # 17a
]


def main() -> None:
    # 0. always start from pristine upstream files so re-runs never stack edits
    subprocess.run(["git", "checkout", "--", *TRACKED], cwd=AV, check=True)

    # 1. new files: compat shims + unity TU inside the tree
    dst = AV / "src" / "aliceVision" / "depthMap" / "cuda" / "hip"
    dst.mkdir(parents=True, exist_ok=True)
    for f in ["cuda_runtime.h", "cuda_fp16.h", "math_constants.h"]:
        shutil.copy2(ROOT / "hip" / "compat" / "include" / f, dst / f)
    (dst / "cheshire").mkdir(exist_ok=True)
    for f in ["cuda_to_hip.h", "bridge.h", "hip_to_cuda.h", "managed_cuda.h", "mipmap_emu.h", "devalloc.h", "env.h", "device_choice.h"]:
        shutil.copy2(ROOT / "hip" / "compat" / "include" / "cheshire" / f, dst / "cheshire" / f)
    shutil.copy2(ROOT / "hip" / "port" / "unity" / "depthmap_device_unity.hip", dst / "depthmap_device_unity.hip")
    # header overlay (2-line change) applied in place
    for rel in ["src/aliceVision/mvsData/ROI.hpp", "src/aliceVision/depthMap/BufPtr.hpp"]:
        p = AV / rel
        t = p.read_text(encoding="utf-8")
        t2 = t.replace("#if defined(__NVCC__)\n", "#if defined(__NVCC__) || defined(__HIPCC__)\n") \
              .replace("#if !defined(__NVCC__)\n", "#if !defined(__NVCC__) && !defined(__HIPCC__)\n")
        if t2 != t:
            p.write_text(t2, encoding="utf-8", newline="\n")

    # 1a. HIP on Windows (ROCm 7.2.1, RX 9070) samples 16-bit float (half4) texture arrays as
    #     zeros (hip/tests/half_tex.hip); float4 arrays work. Use AliceVision's float4 texture
    #     path in HIP builds (2x camera-image VRAM, handled by the memory bridge).
    mh = AV / "src/aliceVision/depthMap/cuda/host/memory.hpp"
    t = mh.read_text(encoding="utf-8")
    t2 = t.replace("// #define ALICEVISION_DEPTHMAP_TEXTURE_USE_UCHAR\n#define ALICEVISION_DEPTHMAP_TEXTURE_USE_HALF\n",
                   "#if defined(__HIP_PLATFORM_AMD__) && defined(CHESHIRE_TEXTURE_FLOAT4)\n"
                   "// cheshire escape hatch: 16-byte float4 camera textures (no half conversions anywhere)\n"
                   "#else\n"
                   "// half4 textures: on HIP-Windows the mip levels are built through a buffer copy because\n"
                   "// surf2Dwrite into 16-bit float arrays is broken there (deviceMipmappedArray.cu, CHESHIRE_HIP)\n"
                   "#define ALICEVISION_DEPTHMAP_TEXTURE_USE_HALF\n"
                   "#endif\n", 1)
    assert t2 != t, "memory.hpp texture defines changed upstream"
    if t2 != t:
        mh.write_text(t2, encoding="utf-8", newline="\n")

    # 1b. clang (OpenMP) cannot capture a structured binding inside an omp region
    #     (DistanceWeighting.cpp: "capturing a structured binding is not yet supported in OpenMP")
    dw = AV / "src/aliceVision/sfm/pipeline/expanding/DistanceWeighting.cpp"
    t = dw.read_text(encoding="utf-8")
    t2 = t.replace("    for (auto & [idView, pointCloud] : perViewObservations)\n    {\n",
                   "    for (auto & viewObs : perViewObservations)\n    {\n"
                   "        const auto& idView = viewObs.first;   // not a structured binding: clang/OpenMP cannot capture those\n"
                   "        auto& pointCloud = viewObs.second;\n", 1)
    if t2 != t:
        dw.write_text(t2, encoding="utf-8", newline="\n")


    # 1d. fused SGM path aggregation: one kernel per volume row instead of three
    #     (profiled on the RX 9070: bestZ 43 %, slice copy 26 %, aggregate 30 % of SGM optimize).
    #     Kernel text: hip/port/sgm_fused/kernel.cuh.txt; host loop: hip/port/sgm_fused/loop.cu.txt.
    #     The original three-kernel loop is kept under #else for TSIM_USE_FLOAT / CHESHIRE_SGM_LEGACY.
    kh = AV / "src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolumeKernels.cuh"
    t = kh.read_text(encoding="utf-8")
    if "volume_agregateCostVolumeAtXinSlicesFused_kernel" not in t:
        ktxt = (ROOT / "hip/port/sgm_fused/kernel.cuh.txt").read_text(encoding="utf-8")
        end = t.rfind("} // namespace depthMap")
        assert end > 0, "namespace end not found in deviceSimilarityVolumeKernels.cuh"
        t = t[:end] + ktxt + t[end:]
        kh.write_text(t, encoding="utf-8", newline="\n")
    sv = AV / "src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolume.cu"
    t = sv.read_text(encoding="utf-8")
    if "Fused_kernel<<<" not in t:
        start_marker = "    CudaDeviceMemoryPitched<TSimAcc, 2>* xzSliceForY_dmpPtr   = &inout_volSliceAccA_dmp; // Y slice\n"
        end_marker = "        std::swap(xzSliceForYm1_dmpPtr, xzSliceForY_dmpPtr);\n    }\n"
        i0 = t.find(start_marker); i1 = t.find(end_marker, i0)
        assert i0 > 0 and i1 > i0, "aggregation loop markers not found in deviceSimilarityVolume.cu"
        i1 += len(end_marker)
        original = t[i0:i1]
        fused = (ROOT / "hip/port/sgm_fused/loop.cu.txt").read_text(encoding="utf-8")
        t = t[:i0] + "#if !defined(TSIM_USE_FLOAT) && !defined(CHESHIRE_SGM_LEGACY)\n" + fused + "#else\n" + original + "#endif\n" + t[i1:]
        sv.write_text(t, encoding="utf-8", newline="\n")

    # 1f. mip levels via buffer + cudaMemcpy2DToArray instead of surf2Dwrite (HIP-Windows drops
    #     surface stores into 16-bit float arrays: hip/tests/surf_probe.hip)
    ma = AV / "src/aliceVision/depthMap/cuda/imageProcessing/deviceMipmappedArray.cu"
    t = ma.read_text(encoding="utf-8")
    if "createMipmappedArrayLevelToBuffer_kernel" not in t:
        anchor = "__host__ void cuda_createMipmappedArrayFromImage("
        assert anchor in t
        t = t.replace(anchor, (ROOT / "hip/port/sgm_fused/miplevel_kernel.cu.txt").read_text(encoding="utf-8") + anchor, 1)
        s0 = "        cudaSurfaceObject_t currentLevel_surf;\n"
        s1 = "        CHECK_CUDA_RETURN_ERROR(cudaDestroyTextureObject(previousLevel_tex));\n"
        i0 = t.find(s0); i1 = t.find(s1, i0)
        assert i0 > 0 and i1 > i0, "mip level surface block not found"
        i1 += len(s1)
        original = t[i0:i1]
        t = t[:i0] + "#ifdef CHESHIRE_HIP\n" + (ROOT / "hip/port/sgm_fused/miplevel_host.cu.txt").read_text(encoding="utf-8") + "#else\n" + original + "#endif\n" + t[i1:]
        ma.write_text(t, encoding="utf-8", newline="\n")

    # 1g. opt-in stage-level syncs (CHESHIRE_PROFILE_SGM=1) before the "... done." log lines in
    #     Sgm.cpp / Refine.cpp so the log timestamps measure GPU stage time without serializing
    #     every launch (scripts/profile_log.py parses them).
    import re as _re
    stage_defs = (
        "#ifdef CHESHIRE_HIP\n#include <cstdlib>\n"
        "static bool cheshire_stage_prof() { static int v = -1; if (v < 0) { v = ::cheshire::env::flag(\"CHESHIRE_PROFILE_SGM\") ? 1 : 0; } return v == 1; }\n"
        "#define CHESHIRE_STAGE_SYNC(s) if (cheshire_stage_prof()) cudaStreamSynchronize(s)\n"
        "#else\n#define CHESHIRE_STAGE_SYNC(s)\n#endif\n")
    for fname, hdr in [("Sgm.cpp", '#include "Sgm.hpp"\n'), ("Refine.cpp", '#include "Refine.hpp"\n')]:
        fp = AV / "src/aliceVision/depthMap" / fname
        t = fp.read_text(encoding="utf-8")
        if "CHESHIRE_STAGE_SYNC" not in t:
            assert hdr in t
            t = t.replace(hdr, hdr + stage_defs, 1)
            t = _re.sub(r'^(\s*)(ALICEVISION_LOG_INFO\(tile << "(?:SGM |Refine |Color optimize )[^"]* done\."\);)',
                        r'\1CHESHIRE_STAGE_SYNC(_stream);\n\1\2', t, flags=_re.M)
            fp.write_text(t, encoding="utf-8", newline="\n")

    # 1h. parallel image prefetch per batch (image cache slot lock + omp prefetch loop); the
    #     prefetch block itself is hip/port/sgm_fused/prefetch.cpp.txt, since step 5t the
    #     once-per-batch loader (needs the accessors 5t adds)
    ich = AV / "src/aliceVision/mvsUtils/ImagesCache.hpp"
    t = ich.read_text(encoding="utf-8")
    if "_slotMutex" not in t:
        assert "    std::vector<std::mutex> _imagesMutexes;\n" in t
        t = t.replace("    std::vector<std::mutex> _imagesMutexes;\n",
                      "    std::vector<std::mutex> _imagesMutexes;\n    std::mutex _slotMutex;  // cheshire: slot bookkeeping, allows parallel loads of different cameras\n", 1)
        ich.write_text(t, encoding="utf-8", newline="\n")
    icc = AV / "src/aliceVision/mvsUtils/ImagesCache.cpp"
    t = icc.read_text(encoding="utf-8")
    if "_slotMutex" not in t:
        f0 = t.find("void ImagesCache<Image>::refreshData(int camId)\n{")
        f1 = t.find("template<typename Image>\nvoid ImagesCache<Image>::refreshImage_sync", f0)
        assert f0 > 0 and f1 > f0, "refreshData not found"
        t = t[:f0] + (ROOT / "hip/port/sgm_fused/imagescache_refresh.cpp.txt").read_text(encoding="utf-8") + "\n" + t[f1:]
        icc.write_text(t, encoding="utf-8", newline="\n")
    dme = AV / "src/aliceVision/depthMap/DepthMapEstimator.cpp"
    t = dme.read_text(encoding="utf-8")
    if "batchCams" not in t:
        anchor = "        // load tile R and corresponding T cameras in device cache\n"
        assert anchor in t, "prefetch anchor not found"
        t = t.replace(anchor, (ROOT / "hip/port/sgm_fused/prefetch.cpp.txt").read_text(encoding="utf-8") + anchor, 1)
        t = t.replace('#include "DepthMapEstimator.hpp"\n', '#include "DepthMapEstimator.hpp"\n#include <aliceVision/alicevision_omp.hpp>\n#include <algorithm>\n', 1)
        dme.write_text(t, encoding="utf-8", newline="\n")

    # 1i. bridge v2 planner: tile parallelism from the VRAM budget, camera images may spill
    #     (hip/port/bridge_v2/planner.cpp.txt replaces the hipMemGetInfo * 0.8 block)
    t = dme.read_text(encoding="utf-8")
    if "cheshire::bridge::budget" not in t:
        p0 = "    // available device memory\n    double deviceMemoryMB;\n"
        p1 = "        nbRemainingTiles = static_cast<int>(std::max(0.0, remainingMemoryMB - rcCamsCostMB) / tileCostMB);\n    }\n"
        i0 = t.find(p0); i1 = t.find(p1, i0)
        assert i0 > 0 and i1 > i0, "planner block not found in DepthMapEstimator.cpp"
        i1 += len(p1)
        original = t[i0:i1]
        t = t[:i0] + "#if defined(CHESHIRE_HIP) || defined(CHESHIRE_BRIDGE_CUDA)\n" \
            + (ROOT / "hip/port/bridge_v2/planner.cpp.txt").read_text(encoding="utf-8") \
            + "#else\n" + original + "#endif\n" + t[i1:]
        # The planner needs cheshire::bridge and the macro that says which backend wired it up.
        # On HIP both arrive through cuda_to_hip.h via the shimmed <cuda_runtime.h>; on CUDA
        # memory.hpp does it (step 1j). Including memory.hpp here makes that true in both cases
        # rather than relying on a transitive include through DeviceCache.hpp.
        inc = '#include "DepthMapEstimator.hpp"\n'
        assert t.count(inc) == 1, "DepthMapEstimator.cpp self-include not found once"
        t = t.replace(inc, inc + "#include <aliceVision/depthMap/cuda/host/memory.hpp>  // cheshire: memory bridge\n", 1)
        dme.write_text(t, encoding="utf-8", newline="\n")

    # 1j. CUDA backend: route memory.hpp's device allocations through the memory bridge.
    #     cuda_to_hip.h cannot do this job here. It works on HIP only because the CUDA names are
    #     absent from the HIP headers, so its inline cudaMalloc/cudaMallocPitch/... shadow
    #     nothing; in a CUDA build <cuda_runtime.h> declares the real ones and they would clash.
    #     A function-like macro is not an option either: AliceVision calls
    #     cudaMallocPitch<Type>(&buf, ...), and a macro does not expand when the next token is
    #     '<' rather than '(', so that call - the main one - would silently bypass the bridge.
    #     Declaring the overloads inside namespace aliceVision::depthMap works because
    #     unqualified lookup searches the enclosing namespaces before the global one, so every
    #     call site in this file binds to them with no source change.
    #
    #     Note what the bridge does and does not cover on CUDA: camera mipmaps are real
    #     cudaMipmappedArrays here (HIP-Windows emulates them with buffers, mipmap_emu.h), and
    #     array allocations do not pass through cudaMalloc. So the Image class stays empty and
    #     the bridge manages volumes and maps - which docs/02 measured as the cheap classes to
    #     spill (5.6x and 1.9x) rather than the expensive one (images, 13x).
    mh = AV / "src/aliceVision/depthMap/cuda/host/memory.hpp"
    t = mh.read_text(encoding="utf-8")
    if "CHESHIRE_BRIDGE_CUDA" not in t:
        # (a) pull the bridge in at file scope. This must happen OUTSIDE the namespace: bridge.h
        #     includes <map>, <mutex>, <string> and friends, and including it inside
        #     aliceVision::depthMap would nest all of those in that namespace.
        inc_anchor = "#include <cuda_runtime.h>\n"
        assert t.count(inc_anchor) == 1, "memory.hpp <cuda_runtime.h> include not found once"
        t = t.replace(inc_anchor, inc_anchor +
                      "\n"
                      "// --- cheshire memory bridge, CUDA backend --------------------------------------\n"
                      "// CHESHIRE_HIP is defined by cuda_to_hip.h, which a HIP build reaches through the\n"
                      "// shimmed <cuda_runtime.h> just included; there the bridge is already wired in and\n"
                      "// this must stay out of the way. Anything else is a real CUDA toolkit.\n"
                      "#ifndef CHESHIRE_HIP\n"
                      "#define CHESHIRE_BRIDGE_CUDA 1\n"
                      "#include \"../hip/cheshire/bridge.h\"\n"
                      "#include \"../hip/cheshire/managed_cuda.h\"\n"
                      "namespace cheshire { namespace devmem {\n"
                      "// Two placement strategies, picked once per process. The bridge places whole buffers\n"
                      "// by class; CUDA unified memory migrates pages on fault. CHESHIRE_CUDA_MANAGED=1\n"
                      "// selects the latter (docs/18). The mode is constant for the process, so an\n"
                      "// allocation and its free always agree on who owns the pointer.\n"
                      "inline cudaError_t malloc(void** p, size_t n)\n"
                      "{ return managed::enabled() ? managed::malloc(p, n) : bridge::malloc(p, n); }\n"
                      "inline cudaError_t mallocPitch(void** p, size_t* pitch, size_t w, size_t h)\n"
                      "{ return managed::enabled() ? managed::mallocPitch(p, pitch, w, h) : bridge::mallocPitch(p, pitch, w, h); }\n"
                      "inline cudaError_t malloc3D(cudaPitchedPtr* pp, cudaExtent e)\n"
                      "{ return managed::enabled() ? managed::malloc3D(pp, e) : bridge::malloc3D(pp, e); }\n"
                      "inline cudaError_t free(void* p)\n"
                      "{ return managed::enabled() ? managed::free(p) : bridge::free(p); }\n"
                      "}}  // namespace cheshire::devmem\n"
                      "#endif\n"
                      "\n"
                      "#if defined(CHESHIRE_BRIDGE_CUDA)\n"
                      "// CHESHIRE_BRIDGE=0 falls back to plain cudaMalloc; CHESHIRE_CUDA_MANAGED=1 to unified memory.\n"
                      "#define CHESHIRE_DEV_MALLOC(p, n)               cheshire::devmem::malloc(reinterpret_cast<void**>(p), (n))\n"
                      "#define CHESHIRE_DEV_MALLOC_PITCH(p, pi, w, h)  cheshire::devmem::mallocPitch(reinterpret_cast<void**>(p), (pi), (w), (h))\n"
                      "#define CHESHIRE_DEV_MALLOC_3D(pp, e)           cheshire::devmem::malloc3D((pp), (e))\n"
                      "#define CHESHIRE_DEV_FREE(p)                    cheshire::devmem::free(p)\n"
                      "#elif defined(CHESHIRE_HIP)\n"
                      "// Device allocations go through the bridge; CHESHIRE_BRIDGE=0 disables it at runtime.\n"
                      "#define CHESHIRE_DEV_MALLOC(p, n)               cheshire::bridge::malloc(reinterpret_cast<void**>(p), (n))\n"
                      "#define CHESHIRE_DEV_MALLOC_PITCH(p, pi, w, h)  cheshire::bridge::mallocPitch(reinterpret_cast<void**>(p), (pi), (w), (h))\n"
                      "#define CHESHIRE_DEV_MALLOC_3D(pp, e)           cheshire::bridge::malloc3D((pp), (e))\n"
                      "#define CHESHIRE_DEV_FREE(p)                    cheshire::bridge::free(p)\n"
                      "#else\n"
                      "#define CHESHIRE_DEV_MALLOC(p, n)               cudaMalloc(reinterpret_cast<void**>(p), (n))\n"
                      "#define CHESHIRE_DEV_MALLOC_PITCH(p, pi, w, h)  cudaMallocPitch(reinterpret_cast<void**>(p), (pi), (w), (h))\n"
                      "#define CHESHIRE_DEV_MALLOC_3D(pp, e)           cudaMalloc3D((pp), (e))\n"
                      "#define CHESHIRE_DEV_FREE(p)                    cudaFree(p)\n"
                      "#endif\n"
                      "// -------------------------------------------------------------------------------\n", 1)
        # (b) name the bridge at the call sites. Declaring overloads inside
        #     aliceVision::depthMap does NOT work: the arguments (float2, __half, cudaPitchedPtr,
        #     cudaExtent) all live in the global namespace, so ADL adds :: back into the
        #     candidate set and every call becomes ambiguous with the real CUDA declaration.
        #     Unqualified lookup stopping at the enclosing namespace does not suppress ADL, it
        #     merges with it. Macros at the five call sites are unambiguous and keep one code
        #     path for both backends (on HIP the bridge is the same function cuda_to_hip.h
        #     would have routed to).
        sites = [
            ("cudaMallocPitch<Type>(&buffer, &this->getPitchRef(), this->getUnpaddedBytesInRow(), this->getUnitsInDim(1))",
             "CHESHIRE_DEV_MALLOC_PITCH(&buffer, &this->getPitchRef(), this->getUnpaddedBytesInRow(), this->getUnitsInDim(1))"),
            ("cudaMalloc3D(&pitchDevPtr, extent)", "CHESHIRE_DEV_MALLOC_3D(&pitchDevPtr, extent)"),
            ("cudaError_t err = cudaFree(buffer);", "cudaError_t err = CHESHIRE_DEV_FREE(buffer);"),
            ("cudaMalloc(&buffer, this->getBytesUnpadded())", "CHESHIRE_DEV_MALLOC(&buffer, this->getBytesUnpadded())"),
            ("CHECK_CUDA_RETURN_ERROR(cudaFree(buffer));", "CHECK_CUDA_RETURN_ERROR(CHESHIRE_DEV_FREE(buffer));"),
        ]
        for old, new in sites:
            assert t.count(old) == 1, f"memory.hpp: expected exactly one '{old}'"
            t = t.replace(old, new, 1)
        mh.write_text(t, encoding="utf-8", newline="\n")

    # 1e. block-height override for the occupancy-derived launch shape (CHESHIRE_BLOCK_Y)
    t = sv.read_text(encoding="utf-8")
    old_blk = ("    if(recommendedBlockSize > 32)\n    {\n        const dim3 recommendedBlock(32, divUp(recommendedBlockSize, 32), 1);\n"
               "        return recommendedBlock;\n    }\n")
    if "CHESHIRE_BLOCK_Y" not in t:
        assert old_blk in t, "getMaxPotentialBlockSize body changed upstream"
        t = t.replace(old_blk, (ROOT / "hip/port/sgm_fused/blocksize.cu.txt").read_text(encoding="utf-8"), 1)
        sv.write_text(t, encoding="utf-8", newline="\n")

    # 1c. opt-in SGM aggregation profiling (CHESHIRE_PROFILE_SGM=1): per-kernel wall time with
    #     device syncs around the three per-row launches. HIP builds only (CHESHIRE_HIP).
    sv = AV / "src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolume.cu"
    t = sv.read_text(encoding="utf-8")
    prof_defs = """#ifdef CHESHIRE_HIP
static double cheshire_prof_acc[3]; static int cheshire_prof_calls; static std::mutex cheshire_prof_mutex;
static bool cheshire_prof_on() { static int v = -1; if (v < 0) { v = ::cheshire::env::flag("CHESHIRE_PROFILE_SGM") ? 1 : 0; } return v == 1; }
static thread_local std::chrono::steady_clock::time_point _cp_t0;
#define CHESHIRE_PROF_BEGIN() if (cheshire_prof_on()) { cudaDeviceSynchronize(); _cp_t0 = std::chrono::steady_clock::now(); }
#define CHESHIRE_PROF_END(i) if (cheshire_prof_on()) { cudaDeviceSynchronize(); std::lock_guard<std::mutex> _cp_g(cheshire_prof_mutex); cheshire_prof_acc[i] += std::chrono::duration<double>(std::chrono::steady_clock::now() - _cp_t0).count(); }
#define CHESHIRE_PROF_REPORT() if (cheshire_prof_on() && (++cheshire_prof_calls % 24 == 0)) std::fprintf(stderr, "[cheshire-prof] SGM aggregate cumulative after %d passes: bestZ %.3f s, getSlice %.3f s, aggregate %.3f s\\n", cheshire_prof_calls, cheshire_prof_acc[0], cheshire_prof_acc[1], cheshire_prof_acc[2]);
#else
#define CHESHIRE_PROF_BEGIN()
#define CHESHIRE_PROF_END(i)
#define CHESHIRE_PROF_REPORT()
#endif
"""
    if "#define CHESHIRE_PROF_BEGIN" not in t:
        t = t.replace('#include "deviceSimilarityVolume.hpp"\n',
                      '#include "deviceSimilarityVolume.hpp"\n#include <chrono>\n#include <cstdlib>\n#include <cstdio>\n', 1)
        t = t.replace("__host__ void cuda_volumeAggregatePath(", prof_defs + "__host__ void cuda_volumeAggregatePath(", 1)
        sv.write_text(t, encoding="utf-8", newline="\n")

    # 2. config.hpp.in
    patch(AV / "src/cmake/config.hpp.in",
          "#define ALICEVISION_HAVE_SYCL() @ALICEVISION_HAVE_SYCL@\n",
          "\n// --- cheshire HIP backend ---\n// HIP build: the CUDA depth-map sources are compiled through a CUDA->HIP compat header,\n"
          "// so ALICEVISION_HAVE_CUDA stays 1 and this flag marks the AMD runtime underneath.\n"
          "#define ALICEVISION_HAVE_HIP() @ALICEVISION_HAVE_HIP@\n")

    # 3. src/CMakeLists.txt: option + detection block after the CUDA block
    patch(AV / "src/CMakeLists.txt",
          'trilean_option(ALICEVISION_USE_SYCL "Enable SYCL" AUTO)\n',
          f'{MARK}\ntrilean_option(ALICEVISION_USE_HIP "Enable HIP (AMD GPUs): compiles the CUDA depth-map backend through a CUDA->HIP compat layer" AUTO)\n')
    hip_block = f'''
# ==============================================================================
{MARK}
# HIP (AMD ROCm). Only considered when no CUDA toolkit was found. The existing CUDA
# depth-map sources are compiled as HIP through src/aliceVision/depthMap/cuda/hip/,
# so from the code's point of view ALICEVISION_HAVE_CUDA is 1.
# ==============================================================================
set(ALICEVISION_HAVE_HIP 0)
if (NOT ALICEVISION_HAVE_CUDA AND NOT ALICEVISION_USE_HIP STREQUAL "OFF")
    include(CheckLanguage)
    check_language(HIP)
    if (NOT CMAKE_HIP_COMPILER)
        if (ALICEVISION_USE_HIP STREQUAL "ON")
            message(SEND_ERROR "Failed to find a HIP compiler (set CMAKE_HIP_COMPILER to ROCm's clang++/clang-cl).")
        endif()
    else()
        enable_language(HIP)
        find_package(hip QUIET)
        if (hip_FOUND)
            set(ALICEVISION_HAVE_HIP 1)
            set(ALICEVISION_HAVE_CUDA 1)
            list(APPEND ALICEVISION_CUDA_LIBRARIES hip::host)
            set(ALICEVISION_HIP_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}/aliceVision/depthMap/cuda/hip")
            # cuda_runtime.h / cuda_fp16.h / math_constants.h shims must win over any real CUDA headers
            include_directories(BEFORE "${{ALICEVISION_HIP_DIR}}")
            add_compile_definitions(__HIP_PLATFORM_AMD__=1)
            # nvcc pre-includes cuda_runtime.h into every .cu; clang does not
            if (CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
                add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:/FI${{ALICEVISION_HIP_DIR}}/cheshire/cuda_to_hip.h>")
                add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:/bigobj>")
            else()
                add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:-include${{ALICEVISION_HIP_DIR}}/cheshire/cuda_to_hip.h>")
            endif()
            add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:-Wno-ignored-attributes>" "$<$<COMPILE_LANGUAGE:HIP>:-Wno-unknown-attributes>")
            if (WIN32)
                # the device-side pass rejects Boost.WinAPI's own __stdcall prototypes next to windows.h
                add_compile_definitions("$<$<COMPILE_LANGUAGE:HIP>:BOOST_USE_WINDOWS_H>" "$<$<COMPILE_LANGUAGE:HIP>:WIN32_LEAN_AND_MEAN>" "$<$<COMPILE_LANGUAGE:HIP>:NOMINMAX>")
            endif()
            option(ALICEVISION_HIP_RDC "HIP relocatable device code (-fgpu-rdc) instead of the unity device TU; broken on Windows ROCm 7.2.1" OFF)
            message(STATUS "HIP found: ${{hip_VERSION}} (architectures: ${{CMAKE_HIP_ARCHITECTURES}})")
        elseif (ALICEVISION_USE_HIP STREQUAL "ON")
            message(SEND_ERROR "Failed to find the hip CMake package (add the ROCm root to CMAKE_PREFIX_PATH).")
        endif()
    endif()
endif()
'''
    patch(AV / "src/CMakeLists.txt",
          "# ==============================================================================\n# SYCL/AdaptiveCpp\n",
          hip_block, after=False)

    # 3c. Bundle search paths. Two upstream defects in one line of the `bundle` target:
    #     it passes -DBUNDLE_LIBS_PATHS=${BUNDLE_LIBS_PATHS} unquoted AND without VERBATIM.
    #     Unquoted, the CMake list expands into separate command-line arguments, so
    #     MakeBundle.cmake receives only the FIRST path and silently drops the rest - the CUDA
    #     toolkit's lib64 has never actually been on that search path. Quoting alone is not
    #     enough either: ninja runs the command through sh, where the semicolons separate
    #     commands, and sh then tries to execute the paths ("Permission denied"). The COMMAND
    #     form with VERBATIM makes CMake escape each argument for the native shell, which is
    #     also correct for the Windows bundles.
    #
    #     Invisible for as long as every dependency was resolvable some other way; PopSIFT,
    #     installed outside the deps prefix, is the first one that was not.
    #     Upstream bug, not ours - candidate for a PR alongside #2179 / #2181.
    top = AV / "CMakeLists.txt"
    t = top.read_text(encoding="utf-8")
    if "VERBATIM" not in t:
        nl_top = "\r\n" if "\r\n" in t else "\n"
        old_bundle = (
            "add_custom_target(bundle" + nl_top
            + "    ${CMAKE_COMMAND}" + nl_top
            + "    -DBUNDLE_INSTALL_PREFIX=${ALICEVISION_BUNDLE_PREFIX}" + nl_top
            + "    -DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" + nl_top
            + "    -DBUNDLE_LIBS_PATHS=${BUNDLE_LIBS_PATHS}" + nl_top
            + "    -DCMAKE_INSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR}" + nl_top
            + "    -P ${CMAKE_CURRENT_SOURCE_DIR}/src/cmake/MakeBundle.cmake" + nl_top
            + ")" + nl_top)
        assert t.count(old_bundle) == 1, "bundle target block not found once in CMakeLists.txt"
        new_bundle = (
            "add_custom_target(bundle" + nl_top
            + "    COMMAND ${CMAKE_COMMAND}" + nl_top
            + "    -DBUNDLE_INSTALL_PREFIX=${ALICEVISION_BUNDLE_PREFIX}" + nl_top
            + "    -DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}" + nl_top
            + "    \"-DBUNDLE_LIBS_PATHS=${BUNDLE_LIBS_PATHS}\"" + nl_top
            + "    -DCMAKE_INSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR}" + nl_top
            + "    -P ${CMAKE_CURRENT_SOURCE_DIR}/src/cmake/MakeBundle.cmake" + nl_top
            + "    VERBATIM" + nl_top
            + ")" + nl_top)
        t = t.replace(old_bundle, new_bundle, 1)
        top.write_text(t, encoding="utf-8", newline="")

    # 3d. The install RUNPATH on Linux. Upstream writes it as "\\$ORIGIN/../lib;\\$ORIGIN", and in a quoted CMake argument
    #     "\\" is a literal backslash, so every binary and library got the RUNPATH `\$ORIGIN/../lib:\$ORIGIN`, which the
    #     loader takes as a directory named "\$ORIGIN" (alicevision/AliceVision#2300, our report). Nothing in a bundle ran
    #     without LD_LIBRARY_PATH=<bundle>/lib, which the pairing wrappers set, so it never showed inside Meshroom. A plain
    #     $ORIGIN is right: CMake expands only ${...} and escapes $ for Ninja and Make itself (both checked, CMake 4.4.5).
    cml = AV / "src/CMakeLists.txt"
    t = cml.read_text(encoding="utf-8")
    old_rp = r'set(CMAKE_INSTALL_RPATH "\\$ORIGIN/../${CMAKE_INSTALL_LIBDIR};\\$ORIGIN")'
    new_rp = 'set(CMAKE_INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR};$ORIGIN")'
    if old_rp in t:
        assert t.count(old_rp) == 1, "the install RUNPATH line is in src/CMakeLists.txt more than once"
        cml.write_text(t.replace(old_rp, new_rp, 1), encoding="utf-8", newline="\n")
    elif new_rp not in t:
        sys.exit("the install RUNPATH line was not found in src/CMakeLists.txt (moved or changed upstream?)")

    # 4. depthMap/CMakeLists.txt: HIP source handling + link line
    dm = AV / "src/aliceVision/depthMap/CMakeLists.txt"
    patch(dm,
          "alicevision_add_library(aliceVision_depthMap_cuda\n",
          f'''{MARK}
if (ALICEVISION_HAVE_HIP)
    set(depthMap_hip_device_sources cuda/hip/depthmap_device_unity.hip)
    if (ALICEVISION_HIP_RDC)
        set(depthMap_hip_device_sources
            cuda/device/DeviceCameraParams.cu cuda/device/DevicePatchPattern.cu
            cuda/imageProcessing/deviceGaussianFilter.cu cuda/imageProcessing/deviceColorConversion.cu
            cuda/imageProcessing/deviceMipmappedArray.cu
            cuda/planeSweeping/deviceDepthSimilarityMap.cu cuda/planeSweeping/deviceSimilarityVolume.cu)
        add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:-fgpu-rdc>")
        add_link_options(-fgpu-rdc --hip-link)
    else()
        # the .cu files are pulled into the unity TU; keep them out of the build
        set_source_files_properties(
            cuda/device/DeviceCameraParams.cu cuda/device/DevicePatchPattern.cu
            cuda/imageProcessing/deviceGaussianFilter.cu cuda/imageProcessing/deviceColorConversion.cu
            cuda/imageProcessing/deviceMipmappedArray.cu
            cuda/planeSweeping/deviceDepthSimilarityMap.cu cuda/planeSweeping/deviceSimilarityVolume.cu
            cuda/host/DeviceCache.cpp cuda/host/patchPattern.cpp
            PROPERTIES HEADER_FILE_ONLY true)
    endif()
    # everything that touches the runtime is compiled by the HIP compiler (host + device passes)
    set_source_files_properties(${{depthMap_hip_device_sources}} ${{depthMap_cuda_host_sources}} ${{depthMap_cuda_imageProcessing_sources}} ${{depthMap_cuda_planeSweeping_sources}} ${{depthMap_cuda_device_sources}}
        PROPERTIES LANGUAGE HIP)
    list(APPEND depthMap_cuda_files_sources ${{depthMap_hip_device_sources}})
endif()

''', after=False)
    t = dm.read_text(encoding="utf-8")
    if "        CUDA::cudart\n" in t:
        t = t.replace("        CUDA::cudart\n", "        ${ALICEVISION_CUDA_LIBRARIES}   # CUDA::cudart, or hip::host on a HIP build\n", 1)
        dm.write_text(t, encoding="utf-8", newline="\n")

    # 4b. GPU descriptor matcher (hip/port/gpu_matcher): exact brute-force 2-NN on the GPU behind
    #     RegionsMatcher, taken for ANN_L2 / BRUTE_FORCE_L2 whenever a device is present. Compiled as
    #     HIP here; the same source is CUDA for an NVIDIA build (ALICEVISION_HAVE_CUDA).
    gm_dst = AV / "src/aliceVision/matching/gpu"
    gm_dst.mkdir(parents=True, exist_ok=True)
    for f in ("gpuMatcher.hpp", "gpuMatcher.cu", "ArrayMatcher_gpuBruteForce.hpp"):
        shutil.copy2(ROOT / "hip" / "port" / "gpu_matcher" / f, gm_dst / f)
    rm = AV / "src/aliceVision/matching/RegionsMatcher.cpp"
    patch(rm, '#include "aliceVision/matching/ArrayMatcher_cascadeHashing.hpp"' + NL,
          '#ifdef ALICEVISION_HAVE_GPU_MATCHER' + NL + '#include "aliceVision/matching/gpu/ArrayMatcher_gpuBruteForce.hpp"  // cheshire' + NL + '#endif' + NL)
    gm_block = """#ifdef ALICEVISION_HAVE_GPU_MATCHER
            // cheshire: exact 2-NN on the GPU instead of the kd-tree / CPU brute force
            if ((matcherType == ANN_L2 || matcherType == BRUTE_FORCE_L2) && gpu::available() && gpu::supportsDim(regions.DescriptorLength()))
            {
                typedef feature::L2_Vectorized<SCALAR> MetricT;
                typedef ArrayMatcher_gpuBruteForce<SCALAR, MetricT> MatcherT;
                out.reset(new matching::RegionsMatcher<MatcherT>(randomNumberGenerator, regions, true));
                return out;
            }
#endif
"""
    patch(rm, "            // Build on the fly unsigned char based Matcher" + NL, gm_block.replace("SCALAR", "unsigned char"))
    patch(rm, "            // Build on the fly float based Matcher" + NL, gm_block.replace("SCALAR", "float"))
    mc = AV / "src/aliceVision/matching/CMakeLists.txt"
    patch(mc, "alicevision_add_library(aliceVision_matching" + NL, f"""{MARK} (GPU matcher)
set(matching_gpu_links "")
if (ALICEVISION_HAVE_CUDA OR ALICEVISION_HAVE_HIP)
    list(APPEND matching_files_headers gpu/gpuMatcher.hpp gpu/ArrayMatcher_gpuBruteForce.hpp)
    list(APPEND matching_files_sources gpu/gpuMatcher.cu)
    if (ALICEVISION_HAVE_HIP)
        set_source_files_properties(gpu/gpuMatcher.cu PROPERTIES LANGUAGE HIP)
    endif()
    set(matching_gpu_links ${{ALICEVISION_CUDA_LIBRARIES}})
endif()

""", after=False)
    patch(mc, "        ${FLANN_LIBRARIES}" + NL, "        ${matching_gpu_links}" + NL)
    patch(mc, "# Unit tests" + NL, f"""{MARK} (GPU matcher)
if (ALICEVISION_HAVE_CUDA OR ALICEVISION_HAVE_HIP)
    target_compile_definitions(aliceVision_matching PRIVATE ALICEVISION_HAVE_GPU_MATCHER=1)
endif()

""", after=False)

    # 4c. Meshroom 2023.3 chunk options for FeatureMatching: the 2023.3 node passes
    #     --rangeStart/--rangeSize (a range of *views*, chunk file = rangeStart/rangeSize) while this
    #     AliceVision chunks *pairs* with --rangeIteration/--rangeBlocksCount. Accept the old pair so
    #     the paired binary is a drop-in: keep the pairs whose first view's index is in the range.
    fm = AV / "src/software/pipeline/main_featureMatching.cpp"
    patch(fm, "    int rangeIteration = 0;" + NL,
          "    int rangeStart = -1;  // cheshire: Meshroom 2023.3 chunking" + NL + "    int rangeSize = -1;" + NL + "    int legacyChunkIndex = -1;" + NL)
    t = fm.read_text(encoding="utf-8")
    if "legacyChunkIndex >= 0" not in t:
        old_prefix = '    const std::string filePrefix = std::to_string(rangeIteration) + ".";'
        if old_prefix not in t:
            sys.exit("filePrefix line not found in main_featureMatching.cpp")
        t = t.replace(old_prefix, '    const std::string filePrefix = std::to_string(legacyChunkIndex >= 0 ? legacyChunkIndex : rangeIteration) + ".";  // cheshire', 1)
        fm.write_text(t, encoding="utf-8", newline=NL)
    patch(fm, '        ("rangeIteration", po::value<int>(&rangeIteration)->default_value(rangeIteration),' + NL,
          '        ("rangeStart", po::value<int>(&rangeStart)->default_value(rangeStart),' + NL
          + '         "cheshire: Meshroom 2023.3 chunking, first view index of the chunk (pairs are selected by their first view).")' + NL
          + '        ("rangeSize", po::value<int>(&rangeSize)->default_value(rangeSize),' + NL
          + '         "cheshire: Meshroom 2023.3 chunking, number of views in the chunk.")' + NL, after=False)
    patch(fm, "    int chunkStart, chunkEnd;" + NL,
          """    // cheshire: Meshroom 2023.3 chunking (--rangeStart/--rangeSize over views)
    if (rangeStart >= 0 && rangeSize > 0)
    {
        std::vector<IndexT> viewIds;
        viewIds.reserve(sfmData.getViews().size());
        for (const auto& v : sfmData.getViews()) viewIds.push_back(v.first);
        std::set<IndexT> chunkViews;
        for (int i = rangeStart; i < rangeStart + rangeSize && i < int(viewIds.size()); ++i) chunkViews.insert(viewIds[i]);
        PairSet chunkPairs;
        for (const auto& pair : allPairs) if (chunkViews.count(pair.first)) chunkPairs.insert(pair);
        ALICEVISION_LOG_INFO("Meshroom 2023.3 chunking: views " << rangeStart << " to " << rangeStart + rangeSize << " -> " << chunkPairs.size() << " of " << allPairs.size() << " pairs.");
        allPairs.swap(chunkPairs);
        legacyChunkIndex = rangeStart / rangeSize;   // output file prefix, as the 2023.3 binary named it
        rangeIteration = 0;                          // the pair range below is then "all of the chunk"
        rangeBlocksCount = 1;
        if (allPairs.empty())
        {
            ALICEVISION_LOG_INFO("No image pair in this chunk.");
            return EXIT_SUCCESS;
        }
    }
""", after=False)

    # 4d. GPU depth map filter (hip/port/gpu_filter): DepthMapFilter's group-vote pass on the GPU
    #     behind Fuser::filterGroupsRC, bit-identical to the CPU pass (double precision, no FMA).
    gf_dst = AV / "src/aliceVision/fuseCut/gpu"
    gf_dst.mkdir(parents=True, exist_ok=True)
    for f in ("depthMapFilterGPU.hpp", "depthMapFilterGPU.cu"):
        shutil.copy2(ROOT / "hip" / "port" / "gpu_filter" / f, gf_dst / f)
    fu = AV / "src/aliceVision/fuseCut/Fuser.cpp"
    patch(fu, '#include <aliceVision/mvsUtils/mapIO.hpp>' + NL,
          '#ifdef ALICEVISION_HAVE_GPU_FILTER' + NL + '#include "aliceVision/fuseCut/gpu/depthMapFilterGPU.hpp"  // cheshire' + NL
          + '#include <atomic>' + NL + '#include <cstdio>' + NL
          # CHESHIRE_GPU_FILTER_CHECK: the per-camera verdicts, summed over the node's parallel loop and printed at exit
          + 'namespace {' + NL
          + 'struct CheshireFilterCheck' + NL + '{' + NL
          + '    std::atomic<long long> cameras{0}, identical{0}, pixels{0}, differing{0};' + NL
          + '    ~CheshireFilterCheck()' + NL + '    {' + NL
          + '        if (cameras.load() > 0)' + NL
          + '            std::fprintf(stderr, "[cheshire] depth map filter check: %lld of %lld cameras identical to the CPU vote pass (%lld of %lld pixels differ)\\n",' + NL
          + '                         identical.load(), cameras.load(), differing.load(), pixels.load());' + NL
          + '    }' + NL + '} g_cheshireFilterCheck;' + NL + '}  // namespace' + NL
          + '#endif' + NL)
    patch(fu, "    StaticVector<int> tcams = _mp.findNearestCamsFromLandmarks(rc, nNearestCams);" + NL,
          """
#ifdef ALICEVISION_HAVE_GPU_FILTER
    // cheshire: the same votes on the GPU (one thread per tc pixel); the per-camera matrix
    // decompositions upstream redoes per pixel are done once here with upstream's own code
    if (gpu::available())
    {
        auto geom = [&](int cam) {
            gpu::CamGeom g{};
            const Matrix3x4& P = _mp.camArr[cam];
            const double pm[12] = {P.m11, P.m12, P.m13, P.m14, P.m21, P.m22, P.m23, P.m24, P.m31, P.m32, P.m33, P.m34};
            for (int i = 0; i < 12; ++i) g.P[i] = pm[i];
            const Matrix3x3& iC = _mp.iCamArr[cam];
            const double im[9] = {iC.m11, iC.m12, iC.m13, iC.m21, iC.m22, iC.m23, iC.m31, iC.m32, iC.m33};
            for (int i = 0; i < 9; ++i) g.iCam[i] = im[i];
            g.C[0] = _mp.CArr[cam].x; g.C[1] = _mp.CArr[cam].y; g.C[2] = _mp.CArr[cam].z;
            Point3d Co; Matrix3x3 Ro, iRo, Ko, iKo, iPo;
            _mp.decomposeProjectionMatrix(Co, Ro, iRo, Ko, iKo, iPo, P);
            const double rp[9] = {iPo.m11, iPo.m12, iPo.m13, iPo.m21, iPo.m22, iPo.m23, iPo.m31, iPo.m32, iPo.m33};
            for (int i = 0; i < 9; ++i) g.riP[i] = rp[i];
            g.rC[0] = Co.x; g.rC[1] = Co.y; g.rC[2] = Co.z;
            g.w = _mp.getWidth(cam); g.h = _mp.getHeight(cam);
            return g;
        };
        gpu::GroupFilter gf;
        bool ok = gf.setRc(depthMap.data(), simMap.data(), geom(rc));
        for (int c = 0; ok && c < tcams.size(); c++)
        {
            const int tc = tcams[c];
            image::Image<float> tcdepthMap;
            mvsUtils::readMap(tc, _mp, mvsUtils::EFileType::depthMap, tcdepthMap);
            if (::cheshire::env::flag("CHESHIRE_GPU_FILTER_DEBUG") && tcdepthMap.height() > 0)
            {
                // one tc pixel through both implementations, printed side by side
                int x = tcdepthMap.width() / 2, y = tcdepthMap.height() / 2;
                while (y < tcdepthMap.height() && !(tcdepthMap(y, x) > 0.0f)) ++y;
                if (y < tcdepthMap.height())
                {
                    const float depth = tcdepthMap(y, x);
                    const Point3d p = _mp.CArr[tc] + (_mp.iCamArr[tc] * Point2d((float)x, (float)y)).normalize() * depth;
                    Pixel pix; _mp.getPixelFor3DPoint(&pix, p, rc);
                    const float pixDepth = (_mp.CArr[rc] - p).size();
                    const double avRcTc = _mp.getCamPixelSizeRcTc(p, rc, tc, 1.0f), avRc = _mp.getCamPixelSize(p, rc, 1.0f);
                    const float pixSize = pixToleranceFactor * _mp.getCamPixelSizePlaneSweepAlpha(p, rc, tc, 1, 1);
                    const float rcd = _mp.isPixelInImage(pix, rc) ? depthMap(pix.y, pix.x) : -999.f;
                    double o[10]; gf.probe(tcdepthMap.data(), geom(tc), x, y, pixToleranceFactor, pixSizeBall, pixSizeBallWSP, o);
                    std::fprintf(stderr, "[cheshire] filter probe rc=%d tc=%d tcpix=(%d,%d) depth=%.9g\\n  CPU: pix=(%d,%d) pixDepth=%.9g avRcTc=%.17g avRc=%.17g pixSize=%.9g rcDepth=%.9g p=(%.17g,%.17g,%.17g)\\n  GPU: pix=(%g,%g) pixDepth=%.9g avRcTc=%.17g avRc=%.17g pixSize=%.9g rcDepth=%.9g p=(%.17g,%.17g,%.17g)\\n",
                                 rc, tc, x, y, depth, pix.x, pix.y, pixDepth, avRcTc, avRc, pixSize, rcd, p.x, p.y, p.z,
                                 o[0], o[1], o[2], o[3], o[4], o[5], o[9], o[6], o[7], o[8]);
                }
            }
            if (tcdepthMap.height() > 0 && tcdepthMap.width() > 0)
                ok = gf.accumulate(tcdepthMap.data(), geom(tc), pixToleranceFactor, pixSizeBall, pixSizeBallWSP);
            if (ok && ::cheshire::env::flag("CHESHIRE_GPU_FILTER_DEBUG"))
            {
                long long cnt = -1; gf.voteCount(&cnt);
                std::fprintf(stderr, "[cheshire] filter votes GPU rc=%d tc=%d (%dx%d): %lld rc pixels voted\\n", rc, tc, tcdepthMap.width(), tcdepthMap.height(), cnt);
            }
        }
        if (ok && gf.result(numOfModalsMap.data()))
        {
            if (::cheshire::env::flag("CHESHIRE_GPU_FILTER_CHECK"))
            {
                // cheshire: the CPU vote pass below, run again into its own buffers (not cleared between
                // cameras, as upstream's; cleared under CHESHIRE_GPU_FILTER_STRICT, as the GPU then does),
                // and its modal counts compared with the GPU's pixel by pixel
                const bool strict = ::cheshire::env::flag("CHESHIRE_GPU_FILTER_STRICT");
                image::Image<unsigned char> cpuModals(w, h, true, 0);
                StaticVector<int> cpuPts;
                cpuPts.reserve(w * h);
                cpuPts.resize_with(w * h, 0);
                for (int c = 0; c < tcams.size(); c++)
                {
                    cpuPts.resize_with(w * h, 0);
                    if (strict)
                        for (int i = 0; i < w * h; i++)
                            cpuPts[i] = 0;
                    const int tc = tcams[c];
                    image::Image<float> tcdepthMap;
                    mvsUtils::readMap(tc, _mp, mvsUtils::EFileType::depthMap, tcdepthMap);
                    if (tcdepthMap.height() > 0 && tcdepthMap.width() > 0)
                    {
                        for (int y = 0; y < tcdepthMap.height(); ++y)
                            for (int x = 0; x < tcdepthMap.width(); ++x)
                            {
                                const float depth = tcdepthMap(y, x);
                                if (depth > 0.0f)
                                {
                                    Point3d p = _mp.CArr[tc] + (_mp.iCamArr[tc] * Point2d((float)x, (float)y)).normalize() * depth;
                                    updateInSurr(pixToleranceFactor, pixSizeBall, pixSizeBallWSP, p, rc, tc, &cpuPts, depthMap, simMap, 1);
                                }
                            }
                        for (int i = 0; i < w * h; i++)
                            cpuModals(i) += static_cast<int>(cpuPts[i] > 0);
                    }
                }
                long long differing = 0;
                for (int i = 0; i < w * h; i++)
                    differing += cpuModals(i) != numOfModalsMap(i) ? 1 : 0;
                g_cheshireFilterCheck.cameras += 1;
                g_cheshireFilterCheck.identical += differing == 0 ? 1 : 0;
                g_cheshireFilterCheck.pixels += (long long)w * h;
                g_cheshireFilterCheck.differing += differing;
                if (differing != 0)
                    ALICEVISION_LOG_WARNING("cheshire: depth map filter check: camera " << rc << ": " << differing << " of " << w * h
                                                                                         << " pixels differ from the CPU vote pass");
            }
            image::writeImageWithFloat(
              getFileNameFromIndex(_mp, rc, mvsUtils::EFileType::nmodMap),
              numOfModalsMap,
              image::ImageWriteOptions().toColorSpace(image::EImageColorSpace::LINEAR).storageDataType(image::EStorageDataType::Float));
            delete numOfPtsMap;
            ALICEVISION_LOG_DEBUG(rc << " solved (GPU).");
            mvsUtils::printfElapsedTime(t1);
            return true;
        }
        ALICEVISION_LOG_WARNING("cheshire: GPU depth map filter failed for camera " << rc << ", falling back to the CPU pass");
    }
#endif
""")
    patch(fu, """            for (int i = 0; i < w * h; i++)
            {
                numOfModalsMap(i) += static_cast<int>((*numOfPtsMap)[i] > 0);
            }
""", """            if (::cheshire::env::flag("CHESHIRE_GPU_FILTER_DEBUG"))   // cheshire diagnostics
            {
                long long cnt = 0;
                for (int i = 0; i < w * h; i++) cnt += (*numOfPtsMap)[i] > 0;
                std::fprintf(stderr, "[cheshire] filter votes CPU rc=%d tc=%d (%dx%d): %lld rc pixels voted\\n", rc, tc, tcdepthMap.width(), tcdepthMap.height(), cnt);
            }
""")
    # the pairing scripts detect the GPU pass from --help: say so in the program description
    df = AV / "src/software/pipeline/main_depthMapFiltering.cpp"
    t = df.read_text(encoding="utf-8")
    old_desc = '"AliceVision depthMapFiltering");'
    if "CHESHIRE_GPU_FILTER" not in t:
        if old_desc not in t:
            sys.exit("depthMapFiltering description not found")
        t = t.replace(old_desc, '"AliceVision depthMapFiltering (cheshire: the group votes run on the GPU when a device is present; CHESHIRE_GPU_FILTER=0 for the CPU pass)");', 1)
        df.write_text(t, encoding="utf-8", newline=NL)

    fc = AV / "src/aliceVision/fuseCut/CMakeLists.txt"
    patch(fc, "alicevision_add_library(aliceVision_fuseCut" + NL, f"""{MARK} (GPU depth map filter)
set(fuseCut_gpu_links "")
if (ALICEVISION_HAVE_CUDA OR ALICEVISION_HAVE_HIP)
    list(APPEND fuseCut_files_headers gpu/depthMapFilterGPU.hpp)
    list(APPEND fuseCut_files_sources gpu/depthMapFilterGPU.cu)
    if (ALICEVISION_HAVE_HIP)
        set_source_files_properties(gpu/depthMapFilterGPU.cu PROPERTIES LANGUAGE HIP)
    endif()
    set(fuseCut_gpu_links ${{ALICEVISION_CUDA_LIBRARIES}})
endif()

""", after=False)
    patch(fc, "        nanoflann::nanoflann" + NL, "        ${fuseCut_gpu_links}" + NL)
    t = fc.read_text(encoding="utf-8")
    if "ALICEVISION_HAVE_GPU_FILTER" not in t:
        # after the library block (ends at the first blank line following PRIVATE_LINKS)
        i = t.index("alicevision_add_library(aliceVision_fuseCut")
        j = t.index(NL + ")" + NL, i) + 3
        t = t[:j] + f"""{MARK} (GPU depth map filter)
if (ALICEVISION_HAVE_CUDA OR ALICEVISION_HAVE_HIP)
    target_compile_definitions(aliceVision_fuseCut PRIVATE ALICEVISION_HAVE_GPU_FILTER=1)
endif()
""" + t[j:]
        fc.write_text(t, encoding="utf-8", newline=NL)


    # 4e. GPU meshing votes (hip/port/gpu_vote): GraphFiller::fillGraph's ray marching on the GPU.
    gv_dst = AV / "src/aliceVision/fuseCut/gpu"
    gv_dst.mkdir(parents=True, exist_ok=True)
    for f in ("graphVoteGPU.hpp", "graphVoteGPU.cu"):
        shutil.copy2(ROOT / "hip" / "port" / "gpu_vote" / f, gv_dst / f)
    gfp = AV / "src/aliceVision/fuseCut/GraphFiller.cpp"
    patch(gfp, '#include <boost/atomic/atomic_ref.hpp>' + NL,
          '#ifdef ALICEVISION_HAVE_GPU_FILTER' + NL + '#include "aliceVision/fuseCut/gpu/graphVoteGPU.hpp"  // cheshire' + NL + '#include <cstdlib>' + NL + '#include <cmath>' + NL + '#endif' + NL)
    patch(gfp, """    // choose random order to prevent waiting
    const unsigned int seed = (unsigned int)_mp.userParams.get<unsigned int>("delaunaycut.seed", 0);
""", """#ifdef ALICEVISION_HAVE_GPU_FILTER
    // cheshire: the same rays on the GPU, one thread each (CHESHIRE_GPU_VOTE=0 for the CPU loop below)
    if (gpu::voteAvailable())
    {
        const uint32_t NONE = 0xffffffffu;
        const size_t nbV = _verticesCoords.size(), nbC = _tetrahedralization.nb_cells();
        std::vector<double> verts(3 * nbV);
        for (size_t i = 0; i < nbV; ++i) { verts[3 * i] = _verticesCoords[i].x; verts[3 * i + 1] = _verticesCoords[i].y; verts[3 * i + 2] = _verticesCoords[i].z; }
        std::vector<uint32_t> cv(4 * nbC), ca(4 * nbC);
        for (size_t c = 0; c < nbC; ++c)
            for (int k = 0; k < 4; ++k) { cv[4 * c + k] = (uint32_t)_tetrahedralization.cell_vertex(c, k); ca[4 * c + k] = (uint32_t)_tetrahedralization.cell_adjacent(c, k); }
        const auto& vcells = _tetrahedralization.getNeighboringCellsPerVertex();
        std::vector<uint32_t> vco(nbV + 1, 0), vcl;
        for (size_t i = 0; i < nbV; ++i) vco[i + 1] = vco[i] + (uint32_t)(i < vcells.size() ? vcells[i].size() : 0);
        vcl.reserve(vco[nbV]);
        for (size_t i = 0; i < nbV && i < vcells.size(); ++i) for (CellIndex c : vcells[i]) vcl.push_back((uint32_t)c);
        std::vector<uint32_t> rv, rc; std::vector<float> rw, rt; std::vector<double> rd, rcc;
        // the weakly-supported-surfaces pass (forceTedgesByGradientIJCV) runs on the GPU too, right after the votes
        const bool forceTEdge = _mp.userParams.get<bool>("delaunaycut.voteFilteringForWeaklySupportedSurfaces", true);
        for (size_t i = 0; i < nbV; ++i)
        {
            const GC_vertexInfo& v = _verticesAttr[i];
            if (!v.isReal()) continue;
            float weight = (float)v.nrc;
            weight = (float)_mp.userParams.get<double>("LargeScale.forceWeight", weight);
            const double maxDist = v.pixSize <= 0.0 ? 0.0 : nPixelSizeBehind * (double)v.pixSize;
            for (int c = 0; c < v.cams.size(); c++)
            {
                const int cam = v.cams[c];
                rv.push_back((uint32_t)i); rc.push_back(_camsVertexes[cam] < 0 ? NONE : (uint32_t)_camsVertexes[cam]);
                rw.push_back(weight); rd.push_back(maxDist);
                if (forceTEdge) rt.push_back((float)nPixelSizeBehind * _mp.getCamPixelSize(_verticesCoords[i], cam));
                rcc.push_back(_mp.CArr[cam].x); rcc.push_back(_mp.CArr[cam].y); rcc.push_back(_mp.CArr[cam].z);
            }
        }
        std::vector<float> attr(8 * nbC);
        for (size_t c = 0; c < nbC; ++c)
        {
            const GC_cellInfo& ci = _cellsAttr[c];
            attr[8 * c] = ci.cellSWeight; attr[8 * c + 1] = ci.cellTWeight;
            for (int k = 0; k < 4; ++k) attr[8 * c + 2 + k] = ci.gEdgeVisWeight[k];
            attr[8 * c + 6] = ci.emptinessScore; attr[8 * c + 7] = ci.on;
        }
        gpu::VoteInput in;
        in.vertices = verts.data(); in.nbVertices = (uint32_t)nbV; in.cellVertices = cv.data(); in.cellAdjacent = ca.data(); in.nbCells = (uint32_t)nbC;
        in.vertexCellsOffset = vco.data(); in.vertexCells = vcl.data();
        in.rayVertex = rv.data(); in.rayCamVertex = rc.data(); in.rayWeight = rw.data(); in.rayMaxDist = rd.data(); in.rayCamCenter = rcc.data();
        in.nbRays = (uint32_t)rv.size(); in.fullWeight = fullWeight; in.rayTedgeDist = forceTEdge ? rt.data() : nullptr;
        ALICEVISION_LOG_INFO("cheshire: " << in.nbRays << " rays, " << nbC << " cells, " << nbV << " vertices to the GPU" << (forceTEdge ? " (votes + weakly supported surfaces)." : "."));
        if (gpu::fillGraph(in, attr.data()))
        {
            for (size_t c = 0; c < nbC; ++c)
            {
                GC_cellInfo& ci = _cellsAttr[c];
                ci.cellSWeight = attr[8 * c]; ci.cellTWeight = attr[8 * c + 1];
                for (int k = 0; k < 4; ++k) ci.gEdgeVisWeight[k] = attr[8 * c + 2 + k];
                ci.emptinessScore = attr[8 * c + 6]; ci.on = attr[8 * c + 7];
            }
            return;
        }
        ALICEVISION_LOG_WARNING("cheshire: GPU meshing votes failed, falling back to the CPU loop");
    }
#endif
    // choose random order to prevent waiting
    const unsigned int seed = (unsigned int)_mp.userParams.get<unsigned int>("delaunaycut.seed", 0);
""", after=False)
    t = gfp.read_text(encoding="utf-8")
    # patch() inserted the block before the anchor and left the anchor: drop the duplicated two lines
    dup = """    // choose random order to prevent waiting
    const unsigned int seed = (unsigned int)_mp.userParams.get<unsigned int>("delaunaycut.seed", 0);
"""
    first = t.find(dup); second = t.find(dup, first + len(dup))
    if second != -1:
        t = t[:second] + t[second + len(dup):]
        gfp.write_text(t, encoding="utf-8", newline=NL)
    patch(gfp, "    const float forceTEdgeDelta = 0.1f;" + NL, """#ifdef ALICEVISION_HAVE_GPU_FILTER
    // cheshire: the ray loop below already ran on the GPU (gpu::fillGraph); only the final cellTWeight update is left.
    // CHESHIRE_GPU_TEDGE_CHECK=1: run the CPU loop as well and report how the two `on` vectors compare.
    std::vector<float> gpuOn;
    if (gpu::tedgesDone())
    {
        if (!::cheshire::env::flag("CHESHIRE_GPU_TEDGE_CHECK"))
        {
            for (GC_cellInfo& c : _cellsAttr)
            {
                const float w = std::max(1.0f, c.cellTWeight) * c.on;
                c.cellTWeight = std::max(c.cellTWeight, std::min(1000000.0f, w));
            }
            return;
        }
        gpuOn.resize(_cellsAttr.size());
        for (size_t i = 0; i < _cellsAttr.size(); ++i) { gpuOn[i] = _cellsAttr[i].on; _cellsAttr[i].on = 0.0f; }
    }
#endif
""", after=False)
    patch(gfp, """    for (GC_cellInfo& c : _cellsAttr)
    {
        const float w = std::max(1.0f, c.cellTWeight) * c.on;
""", """#ifdef ALICEVISION_HAVE_GPU_FILTER
    if (!gpuOn.empty())
    {
        size_t cpuNz = 0, gpuNz = 0, mismatch = 0; double maxDiff = 0.0, sumCpu = 0.0, sumGpu = 0.0;
        for (size_t i = 0; i < _cellsAttr.size(); ++i)
        {
            const float c = _cellsAttr[i].on, g = gpuOn[i];
            cpuNz += c != 0.0f; gpuNz += g != 0.0f; sumCpu += c; sumGpu += g;
            const double d = std::fabs((double)c - (double)g);
            maxDiff = std::max(maxDiff, d);
            if (d > 1e-3 * std::max(1.0, (double)std::fabs(c))) ++mismatch;
            _cellsAttr[i].on = g;   // keep the GPU result, this was a check
        }
        ALICEVISION_LOG_INFO("cheshire: tedge check: cells with on != 0: cpu " << cpuNz << ", gpu " << gpuNz << "; sum cpu " << sumCpu << ", gpu " << sumGpu
                             << "; max |diff| " << maxDiff << "; cells beyond 1e-3 relative: " << mismatch);
    }
#endif
""", after=False)
    # the pairing scripts detect the GPU votes from --help: say so in the program description
    mm = AV / "src/software/pipeline/main_meshing.cpp"
    t = mm.read_text(encoding="utf-8")
    if "CHESHIRE_GPU_VOTE" not in t:
        old_desc = 'CmdLine cmdline("AliceVision meshing");'
        if old_desc not in t:
            sys.exit("meshing description not found")
        t = t.replace(old_desc, 'CmdLine cmdline("AliceVision meshing (cheshire: the graph-weight votes and the weakly-supported-surfaces pass run on the GPU when a device is present; CHESHIRE_GPU_VOTE=0 for the CPU passes)");', 1)
        mm.write_text(t, encoding="utf-8", newline=NL)
    fc = AV / "src/aliceVision/fuseCut/CMakeLists.txt"
    t = fc.read_text(encoding="utf-8")
    if "gpu/graphVoteGPU.cu" not in t:
        t = t.replace("    list(APPEND fuseCut_files_headers gpu/depthMapFilterGPU.hpp)", "    list(APPEND fuseCut_files_headers gpu/depthMapFilterGPU.hpp gpu/graphVoteGPU.hpp)", 1)
        t = t.replace("    list(APPEND fuseCut_files_sources gpu/depthMapFilterGPU.cu)", "    list(APPEND fuseCut_files_sources gpu/depthMapFilterGPU.cu gpu/graphVoteGPU.cu)", 1)
        t = t.replace("        set_source_files_properties(gpu/depthMapFilterGPU.cu PROPERTIES LANGUAGE HIP)", "        set_source_files_properties(gpu/depthMapFilterGPU.cu gpu/graphVoteGPU.cu PROPERTIES LANGUAGE HIP)", 1)
        fc.write_text(t, encoding="utf-8", newline=NL)


    # 4f. GPU texturing (hip/port/gpu_texturing): Texturing::generateTexturesSubSet's per-camera
    #     Laplacian pyramid + rasterisation and the final normalise/fuse on the GPU.
    gt_dst = AV / "src/aliceVision/mesh/gpu"
    gt_dst.mkdir(parents=True, exist_ok=True)
    for f in ("texturingGPU.hpp", "texturingGPU.cu"):
        shutil.copy2(ROOT / "hip" / "port" / "gpu_texturing" / f, gt_dst / f)
    tx = AV / "src/aliceVision/mesh/Texturing.cpp"
    patch(tx, '#include "Texturing.hpp"' + NL,
          '#include <cstdlib>  // cheshire' + NL + '#include <cstdint>' + NL + '#ifdef ALICEVISION_HAVE_GPU_TEX' + NL + '#include "aliceVision/mesh/gpu/texturingGPU.hpp"  // cheshire' + NL + '#include <chrono>' + NL + 'static int cheshirePrefetchDepth = 1;  // cameras read ahead of the one on the GPU (image cache slots - 1)' + NL + 'static bool cheshireAtlasPadded = false;  // the GPU already ran writeTexture edge padding on this atlas' + NL + 'static aliceVision::image::Image<aliceVision::image::RGBfColor>* cheshireResizedAtlas = nullptr;  // the GPU already downscaled this atlas (step 5j)' + NL + '#endif' + NL)
    # chunk size: what the card holds (the host keeps one atlas at a time on the GPU path)
    patch(tx, '    ALICEVISION_LOG_INFO("Total amount of available RAM: " << availableRam << " MB.");' + NL, """#ifdef ALICEVISION_HAVE_GPU_TEX
    // cheshire: the accumulators live in VRAM, so the chunk is what the card holds
    if (imageType != mvsUtils::EFileType::normalMap && gpu::texAvailable())
    {
        const int slots = gpu::maxAtlasSlots(texParams.textureSide, texParams.nbBand, mp.getMaxImageWidth(), mp.getMaxImageHeight(), (std::uint32_t)mesh->tris.size());
        if (slots >= 1)
        {
            nbAtlasMax = std::min(nbAtlas, slots);
            ALICEVISION_LOG_INFO("cheshire: " << slots << " atlas slots fit in VRAM, processing by chunks of " << nbAtlasMax);
            // the host holds no atlas pyramids on this path; if the images fit in RAM keep them all,
            // so a second chunk re-reads nothing (4 GB margin for the mesh, one atlas and the writer)
            const std::size_t allImagesMB = std::size_t(mp.ncams) * imageMaxMemSize;
            if (availableRam > 4096 && std::size_t(availableRam - 4096) > allImagesMB)
            {
                imageCache.setCacheSize(mp.ncams);
                cheshirePrefetchDepth = 4;
                ALICEVISION_LOG_INFO("cheshire: keeping all " << mp.ncams << " images in RAM (" << allImagesMB << " MB), reading 4 cameras ahead");
            }
            else if (availableRam > 4096 && std::size_t(availableRam - 4096) > 5 * imageMaxMemSize)
            {
                imageCache.setCacheSize(5);
                cheshirePrefetchDepth = 4;
                ALICEVISION_LOG_INFO("cheshire: reading 4 cameras ahead");
            }
        }
    }
#endif
""", after=False)
    patch(tx, '    ALICEVISION_LOG_INFO("Reading pixel color.");' + NL, """#ifdef ALICEVISION_HAVE_GPU_TEX
    // cheshire: per camera, upload the image; pyramid, rasterisation and the final fuse on the GPU
    if (imageType != mvsUtils::EFileType::normalMap && gpu::texAvailable())
    {
        const bool log = ::cheshire::env::flag("CHESHIRE_GPU_TEX_LOG");
        gpu::Texturer tex;
        bool ok = tex.init((int)atlasIDs.size(), texParams.textureSide, texParams.nbBand, texParams.multiBandDownscale, mp.getMaxImageWidth(), mp.getMaxImageHeight());
        if (ok)
        {
            // triangle tables for this chunk's atlases: 3D vertices and texture-pixel positions (UDIM tile remapped)
            const std::uint32_t nbTris = (std::uint32_t)mesh->tris.size();
            std::vector<double> tp(std::size_t(nbTris) * 9, 0.0), tpx(std::size_t(nbTris) * 6, 0.0);
            const StaticVector<Point2d>& uvCoords = mesh->uvCoords;
            for (const std::size_t atlasID : atlasIDs)
                for (std::size_t i = 0; i < _atlases[atlasID].size(); ++i)
                {
                    const int triangleId = _atlases[atlasID][i];
                    auto& triangleUvIds = mesh->trisUvIds[triangleId];
                    Point2d udimBL;
                    udimBL.x = std::floor(std::min({uvCoords[triangleUvIds[0]].x, uvCoords[triangleUvIds[1]].x, uvCoords[triangleUvIds[2]].x}));
                    udimBL.y = std::floor(std::min({uvCoords[triangleUvIds[0]].y, uvCoords[triangleUvIds[1]].y, uvCoords[triangleUvIds[2]].y}));
                    for (int k = 0; k < 3; ++k)
                    {
                        const Point3d& pt = mesh->pts[mesh->tris[triangleId].v[k]];
                        double* o = &tp[std::size_t(triangleId) * 9 + k * 3];
                        o[0] = pt.x; o[1] = pt.y; o[2] = pt.z;
                        Point2d uv = uvCoords[triangleUvIds.m[k]];
                        uv = uv - udimBL;
                        const Point2d pix = uv * texParams.textureSide;
                        tpx[std::size_t(triangleId) * 6 + k * 2] = pix.x;
                        tpx[std::size_t(triangleId) * 6 + k * 2 + 1] = pix.y;
                    }
                }
            ok = tex.setTriangles(nbTris, tp.data(), tpx.data());
        }
        double loadSec = 0.0;
        int prefetched = -1;   // highest camera id already handed to the cache's reader threads
        std::vector<std::uint32_t> ids;
        std::vector<float> scores;
        for (int camId = 0; ok && camId < (int)contributionsPerCamera.size(); ++camId)
        {
            const std::map<AtlasIndex, std::vector<ScorePerTriangle>>& cameraContributions = contributionsPerCamera[camId];
            if (cameraContributions.empty())
            {
                ALICEVISION_LOG_INFO("- camera " << mp.getViewId(camId) << " (" << camId + 1 << "/" << mp.ncams << ") unused.");
                continue;
            }
            ALICEVISION_LOG_INFO("- camera " << mp.getViewId(camId) << " (" << camId + 1 << "/" << mp.ncams << ") with contributions to "
                                             << cameraContributions.size() << " texture files:");
            const auto tl0 = std::chrono::steady_clock::now();
            auto imgPtr = imageCache.getImg_sync(camId);
            const image::Image<image::RGBfColor>& camImg = *imgPtr;
            loadSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();

            if (camImg.width() != mp.getWidth(camId) || camImg.height() != mp.getHeight(camId))
            {
                ok = false;
                break;
            }
            const Matrix3x4& M = mp.camArr[camId];
            const double P[12] = {M.m11, M.m12, M.m13, M.m14, M.m21, M.m22, M.m23, M.m24, M.m31, M.m32, M.m33, M.m34};
            ok = tex.setCamera(reinterpret_cast<const float*>(camImg.data()), camImg.width(), camImg.height(), P);
            // read the next used cameras' images while this one is rasterised: the cache loads
            // different cameras concurrently, one thread each, up to its slot count minus this one
            for (int next = camId + 1, ahead = 0; next < (int)contributionsPerCamera.size() && ahead < cheshirePrefetchDepth; ++next)
                if (!contributionsPerCamera[next].empty())
                {
                    if (next > prefetched)
                    {
                        imageCache.refreshImage_async(next);
                        prefetched = next;
                    }
                    ++ahead;
                }
            for (const auto& c : cameraContributions)
            {
                if (!ok)
                    break;
                const AtlasIndex atlasID = c.first;
                const int slot = (int)(std::find(atlasIDs.begin(), atlasIDs.end(), atlasID) - atlasIDs.begin());
                ALICEVISION_LOG_INFO("  - Texture file: " << atlasID + 1);
                for (int band = 0; ok && band < (int)c.second.size(); ++band)
                {
                    const ScorePerTriangle& trianglesId = c.second[band];
                    ALICEVISION_LOG_INFO("      - band " << band + 1 << ": " << trianglesId.size() << " triangles.");
                    ids.resize(trianglesId.size());
                    scores.resize(trianglesId.size());
                    for (std::size_t i = 0; i < trianglesId.size(); ++i)
                    {
                        ids[i] = std::get<0>(trianglesId[i]);
                        scores[i] = texParams.useScore ? std::get<1>(trianglesId[i]) : 1.0f;
                    }
                    ok = tex.raster(slot, band, ids.data(), scores.data(), (std::uint32_t)ids.size());
                }
            }
        }
        for (std::size_t s = 0; ok && s < atlasIDs.size(); ++s)
        {
            const std::size_t atlasID = atlasIDs[s];
            ALICEVISION_LOG_INFO("Create texture " << atlasID + 1);
            AccuImage atlasTexture;
            atlasTexture.resize(texParams.textureSide, texParams.textureSide);
            // cheshire: the edge padding runs on the device before the download (step 5d)
            const int gpuPad = (!texParams.fillHoles && texParams.padding > 0) ? int(texParams.padding) * 3 : 0;
            // cheshire: the downscale too (step 5j): OIIO's lanczos3 resize transcribed on the device
            image::Image<image::RGBfColor> cheshireSmall;
            float* cheshireSmallPtr = nullptr;
            if (texParams.downscale > 1 && ::cheshire::env::flag(\"CHESHIRE_GPU_RESIZE\", true))   // =0: the host resize
            {
                const int smallSide = int(texParams.textureSide) / int(texParams.downscale);   // not 'small': windows.h defines it
                cheshireSmall.resize(smallSide, smallSide);
                cheshireSmallPtr = reinterpret_cast<float*>(cheshireSmall.data());
            }
            ok = tex.finish((int)s, reinterpret_cast<float*>(atlasTexture.img.data()), atlasTexture.imgCount.data(), gpuPad, int(texParams.downscale), cheshireSmallPtr);
            if (!ok)
                break;
            cheshireAtlasPadded = gpuPad > 0;
            cheshireResizedAtlas = cheshireSmallPtr ? &cheshireSmall : nullptr;
            writeTexture(atlasTexture, atlasID, outPath, textureFileType, -1, imageType);
            cheshireAtlasPadded = false;
            cheshireResizedAtlas = nullptr;
        }
        if (log)
            ALICEVISION_LOG_INFO("cheshire texturing profile: image loads " << loadSec << " s, uploads " << tex.uploadSec << " s, pyramids " << tex.pyramidSec
                                                                            << " s, rasterisation " << tex.rasterSec << " s, finish " << tex.finishSec << " s");
        if (ok)
            return;
        ALICEVISION_LOG_WARNING("cheshire: GPU texturing failed, falling back to the CPU loop");
    }
#endif
""")
    # parallel triangle scoring (Texturing::generateTexturesSubSet): the single-threaded selection of
    # the best cameras per triangle scored into per-range lists in parallel and merged in triangle
    # order, so the lists are exactly the sequential ones
    patch(tx, """        // iterate over atlas' triangles
        for (size_t i = 0; i < _atlases[atlasID].size(); ++i)
        {
            int triangleID = _atlases[atlasID][i];
""", """        // cheshire: contiguous triangle ranges scored in parallel into their own lists, merged in order below
        const std::size_t nbAtlasTris = _atlases[atlasID].size();
        int nbParts = std::max(1, std::min(256, (int)(nbAtlasTris / 2048)));
        nbParts = std::max(1, int(::cheshire::env::integer("CHESHIRE_TEX_PARTS", nbParts)));   // 1: the sequential loop
        std::vector<std::vector<std::map<AtlasIndex, std::vector<ScorePerTriangle>>>> partialContributions(
          nbParts, std::vector<std::map<AtlasIndex, std::vector<ScorePerTriangle>>>(mp.ncams));
#pragma omp parallel for schedule(static)
        for (int part = 0; part < nbParts; ++part)
        for (size_t i = nbAtlasTris * part / nbParts; i < nbAtlasTris * (part + 1) / nbParts; ++i)
        {
            auto& contributionsPerCamera = partialContributions[part];
            int triangleID = _atlases[atlasID][i];
""", after=False)
    t = tx.read_text(encoding="utf-8")
    dup = """        // iterate over atlas' triangles
        for (size_t i = 0; i < _atlases[atlasID].size(); ++i)
        {
            int triangleID = _atlases[atlasID][i];
"""
    if t.count(dup) == 1:
        t = t.replace(dup, "", 1)
        tx.write_text(t, encoding="utf-8", newline=NL)
    patch(tx, """                if (contrib + 1 == texParams.multiBandNbContrib[band])
                {
                    ++band;
                }
            }
        }
    }

    ALICEVISION_LOG_INFO("Reading pixel color.");""", """                if (contrib + 1 == texParams.multiBandNbContrib[band])
                {
                    ++band;
                }
            }
        }
        for (int part = 0; part < nbParts; ++part)
            for (int camId = 0; camId < mp.ncams; ++camId)
                for (auto& perAtlas : partialContributions[part][camId])
                {
                    auto& camContribution = contributionsPerCamera[camId];
                    if (camContribution.find(perAtlas.first) == camContribution.end())
                        camContribution[perAtlas.first].resize(texParams.nbBand);
                    auto& dst = camContribution.at(perAtlas.first);
                    for (std::size_t band = 0; band < perAtlas.second.size(); ++band)
                        dst[band].insert(dst[band].end(), perAtlas.second[band].begin(), perAtlas.second[band].end());
                }
    }
    if (::cheshire::env::flag("CHESHIRE_GPU_TEX_LOG"))
    {
        // order-sensitive checksum of every (camera, atlas, band) list, to compare CHESHIRE_TEX_PARTS=1 against the default
        std::uint64_t h = 1469598103934665603ull; std::size_t n = 0;
        for (std::size_t camId = 0; camId < contributionsPerCamera.size(); ++camId)
            for (const auto& perAtlas : contributionsPerCamera[camId])
                for (std::size_t band = 0; band < perAtlas.second.size(); ++band)
                    for (const auto& ts : perAtlas.second[band])
                    {
                        const std::uint64_t v[4] = {camId, perAtlas.first * 16 + band, ts.first, (std::uint64_t)ts.second};
                        for (std::uint64_t x : v) { h ^= x; h *= 1099511628211ull; }
                        ++n;
                    }
        ALICEVISION_LOG_INFO("cheshire: contributions checksum " << std::hex << h << std::dec << " over " << n << " entries");
    }

    ALICEVISION_LOG_INFO("Reading pixel color.");""", after=False)
    t = tx.read_text(encoding="utf-8")
    dup = """                if (contrib + 1 == texParams.multiBandNbContrib[band])
                {
                    ++band;
                }
            }
        }
    }

    ALICEVISION_LOG_INFO("Reading pixel color.");"""
    if t.count(dup) == 1:   # the original anchor left after the inserted block
        t = t.replace(dup, "", 1)
        tx.write_text(t, encoding="utf-8", newline=NL)
    # the pairing scripts detect the GPU pass from --help: say so in the program description
    mt = AV / "src/software/pipeline/main_texturing.cpp"
    t = mt.read_text(encoding="utf-8")
    if "CHESHIRE_GPU_TEX" not in t:
        old_desc = 'CmdLine cmdline("AliceVision texturing");'
        if old_desc not in t:
            sys.exit("texturing description not found")
        t = t.replace(old_desc, 'CmdLine cmdline("AliceVision texturing (cheshire: the per-camera pyramid and rasterisation run on the GPU when a device is present; CHESHIRE_GPU_TEX=0 for the CPU pass)");', 1)
        mt.write_text(t, encoding="utf-8", newline=NL)
    mc = AV / "src/aliceVision/mesh/CMakeLists.txt"
    patch(mc, "alicevision_add_library(aliceVision_mesh" + NL, MARK + """ (GPU texturing)
set(mesh_gpu_links "")
if (ALICEVISION_HAVE_CUDA OR ALICEVISION_HAVE_HIP)
    # vcpkg's OpenMeshConfig.cmake exports INTERFACE_COMPILE_OPTIONS "/bigobj" with no language
    # guard (pybind11 does the same thing correctly, as $<$<COMPILE_LANGUAGE:CXX>:/bigobj>), so it
    # reaches this target's CUDA sources too. nvcc on Windows reads a leading '/' as a file path
    # and dies with "A single input file is required for a non-link phase when an outputfile is
    # specified". mesh is the only CUDA-bearing target that links OpenMesh, which is why nothing
    # hit this before the GPU texturing port. Re-state the option, guarded.
    foreach(_om_target OpenMeshCore OpenMeshTools)
        if (TARGET ${_om_target})
            get_target_property(_om_opts ${_om_target} INTERFACE_COMPILE_OPTIONS)
            if (_om_opts AND "/bigobj" IN_LIST _om_opts)
                list(REMOVE_ITEM _om_opts "/bigobj")
                list(APPEND _om_opts "$<$<COMPILE_LANGUAGE:C,CXX>:/bigobj>")
                set_target_properties(${_om_target} PROPERTIES INTERFACE_COMPILE_OPTIONS "${_om_opts}")
            endif()
        endif()
    endforeach()
    list(APPEND mesh_files_headers gpu/texturingGPU.hpp)
    list(APPEND mesh_files_sources gpu/texturingGPU.cu)
    if (ALICEVISION_HAVE_HIP)
        set_source_files_properties(gpu/texturingGPU.cu PROPERTIES LANGUAGE HIP)
    endif()
    set(mesh_gpu_links ${ALICEVISION_CUDA_LIBRARIES})
endif()

""", after=False)
    patch(mc, "        OpenMeshCore" + NL, "        ${mesh_gpu_links}" + NL)
    t = mc.read_text(encoding="utf-8")
    if "ALICEVISION_HAVE_GPU_TEX" not in t:
        i = t.index("alicevision_add_library(aliceVision_mesh")
        j = t.index(NL + ")" + NL, i) + 3
        t = t[:j] + MARK + """ (GPU texturing)
if (ALICEVISION_HAVE_CUDA OR ALICEVISION_HAVE_HIP)
    target_compile_definitions(aliceVision_mesh PRIVATE ALICEVISION_HAVE_GPU_TEX=1)
endif()
""" + t[j:]
        mc.write_text(t, encoding="utf-8", newline=NL)


    # 4g. Meshing CPU quick wins, all exact:
    #     - the cells-around-each-vertex table by counting instead of a map of sets (47 s -> ~1 s on
    #       21.7 M cells; same ascending, duplicate-free lists; CHESHIRE_MESH_OLD_NEIGHBOURS=1 keeps
    #       upstream's construction, and CHESHIRE_GPU_VOTE_LOG=1 logs a checksum of the table)
    #     - nanoflann index builds on every core (1.9 builds the same tree from any thread count)
    #     - timestamps around the graph build, the max-flow and the labelling in binarize
    tz = AV / "src/aliceVision/fuseCut/Tetrahedralization.cpp"
    patch(tz, "void Tetrahedralization::updateVertexToCellsCache(const size_t verticesCount)" + NL + "{" + NL,
          """    // cheshire: cells are visited in ascending order and each cell lists a vertex once, so
    // counting then appending gives exactly the ascending, duplicate-free lists the map of sets did
    if (!::cheshire::env::flag("CHESHIRE_MESH_OLD_NEIGHBOURS"))
    {
        _neighboringCellsPerVertex.clear();
        _neighboringCellsPerVertex.resize(verticesCount);
        std::vector<std::uint32_t> counts(verticesCount, 0);
        const CellIndex nbC = nb_cells();
        for (CellIndex ci = 0; ci < nbC; ++ci)
            for (VertexIndex k = 0; k < 4; ++k)
            {
                const VertexIndex vi = cell_vertex(ci, k);
                if (vi == GEO::NO_VERTEX || vi >= verticesCount)
                    continue;
                ++counts[vi];
            }
        for (size_t vi = 0; vi < verticesCount; ++vi)
            _neighboringCellsPerVertex[vi].reserve(counts[vi]);
        for (CellIndex ci = 0; ci < nbC; ++ci)
            for (VertexIndex k = 0; k < 4; ++k)
            {
                const VertexIndex vi = cell_vertex(ci, k);
                if (vi == GEO::NO_VERTEX || vi >= verticesCount)
                    continue;
                _neighboringCellsPerVertex[vi].push_back(ci);
            }
        if (::cheshire::env::flag("CHESHIRE_GPU_VOTE_LOG"))
        {
            // build upstream's table as well and compare list for list
            std::map<VertexIndex, std::set<CellIndex>> tmp;
            for (CellIndex ci = 0; ci < nbC; ++ci)
                for (VertexIndex k = 0; k < 4; ++k)
                {
                    const VertexIndex vi = cell_vertex(ci, k);
                    if (vi == GEO::NO_VERTEX || vi >= verticesCount)
                        continue;
                    tmp[vi].insert(ci);
                }
            std::size_t bad = 0, n = 0;
            for (size_t vi = 0; vi < verticesCount; ++vi)
            {
                const auto it = tmp.find(vi);
                const std::vector<CellIndex> ref = it == tmp.end() ? std::vector<CellIndex>() : std::vector<CellIndex>(it->second.begin(), it->second.end());
                n += ref.size();
                if (ref != _neighboringCellsPerVertex[vi]) ++bad;
            }
            ALICEVISION_LOG_INFO("cheshire: neighbour table check: " << verticesCount << " vertices, " << n << " entries, lists differing from upstream's construction: " << bad);
        }
        return;
    }
""")
    patch(tz, """    _neighboringCellsPerVertex.resize(verticesCount);
    for (const auto& it : neighboringCellsPerVertexTmp)
    {
        const std::set<CellIndex>& input = it.second;
        std::vector<CellIndex>& output = _neighboringCellsPerVertex[it.first];
        output.assign(input.begin(), input.end());
    }
""", """""")
    t = tz.read_text(encoding="utf-8")
    if "#include <cstdlib>  // cheshire" not in t:
        i = t.index("#include")
        t = t[:i] + "#include <cstdlib>  // cheshire" + NL + "#include <cstdint>" + NL + "#include <aliceVision/system/Logger.hpp>" + NL + t[i:]
        tz.write_text(t, encoding="utf-8", newline=NL)
    for rel, old in (("src/aliceVision/fuseCut/PointCloud.cpp", "nanoflann::KDTreeSingleIndexAdaptorParams(MAX_LEAF_ELEMENTS)"),
                     ("src/aliceVision/fuseCut/Kdtree.hpp", "nanoflann::KDTreeSingleIndexAdaptorParams(MAX_LEAF_ELEMENTS)")):
        f = AV / rel
        t = f.read_text(encoding="utf-8")
        if "n_thread_build" not in t and "cheshireKdThreads()" not in t:
            new = "nanoflann::KDTreeSingleIndexAdaptorParams(MAX_LEAF_ELEMENTS, nanoflann::KDTreeSingleIndexAdaptorFlags::None, std::max(1u, std::thread::hardware_concurrency()))  /* cheshire: parallel build */"
            t = t.replace(old, new)
            i = t.index("#include")
            t = t[:i] + "#include <thread>  // cheshire" + NL + "#include <algorithm>" + NL + t[i:]
            f.write_text(t, encoding="utf-8", newline=NL)
    patch(gfp, "    const float CONSTalphaVIS = 1.0f;" + NL, "    ALICEVISION_LOG_INFO(\"cheshire: s-t edges added.\");" + NL, after=False)
    patch(gfp, "    // Find graph-cut solution" + NL, "    ALICEVISION_LOG_INFO(\"cheshire: graph built.\");" + NL, after=False)
    patch(gfp, "    _cellIsFull.resize(nbCells);" + NL, "    ALICEVISION_LOG_INFO(\"cheshire: max-flow done, labelling cells.\");" + NL, after=False)
    patch(mm, "                    gfiller.binarize();" + NL, "                    ALICEVISION_LOG_INFO(\"cheshire: binarize returned.\");" + NL)


    # 4h. CSR max-flow graph (hip/port/meshing_csr/MaxFlow_CSR.hpp): the same s-t graph laid out as a
    #     compressed sparse row graph with every node's out-edges in adjacency-list order, so
    #     Boykov-Kolmogorov sees the same edges in the same order; 66 s of graph build and 25 s of
    #     teardown become a few seconds. CHESHIRE_MAXFLOW_ADJLIST=1 keeps upstream's class,
    #     CHESHIRE_MAXFLOW_CHECK=1 runs both on the same graph and compares.
    shutil.copy2(ROOT / "hip" / "port" / "meshing_csr" / "MaxFlow_CSR.hpp", AV / "src/aliceVision/fuseCut/MaxFlow_CSR.hpp")
    # the GPU min-cut (hip/port/gpu_maxflow) next to the other fuseCut GPU sources
    for f in ("maxflowGPU.hpp", "maxflowGPU.cu"):
        shutil.copy2(ROOT / "hip" / "port" / "gpu_maxflow" / f, gv_dst / f)
    fc = AV / "src/aliceVision/fuseCut/CMakeLists.txt"
    t = fc.read_text(encoding="utf-8")
    if "gpu/maxflowGPU.cu" not in t:
        t = t.replace("gpu/depthMapFilterGPU.hpp gpu/graphVoteGPU.hpp)", "gpu/depthMapFilterGPU.hpp gpu/graphVoteGPU.hpp gpu/maxflowGPU.hpp)", 1)
        t = t.replace("gpu/depthMapFilterGPU.cu gpu/graphVoteGPU.cu)", "gpu/depthMapFilterGPU.cu gpu/graphVoteGPU.cu gpu/maxflowGPU.cu)", 1)
        t = t.replace("set_source_files_properties(gpu/depthMapFilterGPU.cu gpu/graphVoteGPU.cu PROPERTIES LANGUAGE HIP)", "set_source_files_properties(gpu/depthMapFilterGPU.cu gpu/graphVoteGPU.cu gpu/maxflowGPU.cu PROPERTIES LANGUAGE HIP)", 1)
        if "gpu/maxflowGPU.cu" not in t:
            sys.exit("fuseCut CMake GPU source lists not found")
        fc.write_text(t, encoding="utf-8", newline=NL)
    gfh = AV / "src/aliceVision/fuseCut/GraphFiller.hpp"
    patch(gfh, "    void binarize();" + NL, "    template<class MaxFlowT> float binarizeImpl(std::vector<bool>& cellIsFull);  // cheshire" + NL)
    patch(gfp, "#include <aliceVision/fuseCut/MaxFlow_AdjList.hpp>" + NL, "#include <aliceVision/fuseCut/MaxFlow_CSR.hpp>  // cheshire" + NL)
    t = gfp.read_text(encoding="utf-8")
    old_head = """void GraphFiller::binarize()
{
    const std::size_t nbCells = _cellsAttr.size();

    MaxFlow_AdjList maxFlowGraph(nbCells);
"""
    new_head = """void GraphFiller::binarize()
{
    // cheshire: the CSR graph by default (the same edges in the same order, a fraction of the build
    // and teardown time); CHESHIRE_MAXFLOW_ADJLIST=1 keeps upstream's adjacency list, and
    // CHESHIRE_MAXFLOW_CHECK=1 runs both on the same graph and compares flow value and labelling
    if (::cheshire::env::flag("CHESHIRE_MAXFLOW_CHECK"))
    {
        std::vector<bool> csrFull, adjFull;
        const float fCsr = binarizeImpl<MaxFlow_CSR>(csrFull);
        const float fAdj = binarizeImpl<MaxFlow_AdjList>(adjFull);
        std::size_t diff = 0;
        for (std::size_t i = 0; i < csrFull.size(); ++i)
            diff += (csrFull[i] != adjFull[i]);
        ALICEVISION_LOG_INFO("cheshire: max-flow check: CSR flow " << fCsr << ", adjacency-list flow " << fAdj << (fCsr == fAdj ? " (identical)" : " (DIFFERENT)")
                                                                  << "; cells labelled differently: " << diff << " of " << csrFull.size());
        _cellIsFull.swap(csrFull);
    }
    else if (::cheshire::env::flag("CHESHIRE_MAXFLOW_ADJLIST"))
        binarizeImpl<MaxFlow_AdjList>(_cellIsFull);
    else
        binarizeImpl<MaxFlow_CSR>(_cellIsFull);
    _cellsAttr.clear();
}

template<class MaxFlowT>
float GraphFiller::binarizeImpl(std::vector<bool>& cellIsFull)
{
    const std::size_t nbCells = _cellsAttr.size();

    MaxFlowT maxFlowGraph(nbCells);
"""
    if old_head in t:
        t = t.replace(old_head, new_head, 1)
        t = t.replace("""    //Clear graph
    _cellsAttr.clear();

""", "", 1)
        old_tail = """    _cellIsFull.resize(nbCells);
    std::size_t nbFullCells = 0;
    for (CellIndex ci = 0; ci < nbCells; ++ci)
    {
        _cellIsFull[ci] = maxFlowGraph.isTarget(ci);
        nbFullCells += _cellIsFull[ci];
    }
}"""
        new_tail = """    cellIsFull.resize(nbCells);
    std::size_t nbFullCells = 0;
    for (CellIndex ci = 0; ci < nbCells; ++ci)
    {
        cellIsFull[ci] = maxFlowGraph.isTarget(ci);
        nbFullCells += cellIsFull[ci];
    }
    ALICEVISION_LOG_INFO("cheshire: max-flow value " << totalFlow << ", full cells " << nbFullCells);
    return totalFlow;
}"""
        if old_tail not in t:
            sys.exit("binarize tail not found")
        t = t.replace(old_tail, new_tail, 1)
        gfp.write_text(t, encoding="utf-8", newline=NL)
    elif "binarizeImpl<MaxFlow_CSR>" not in t:
        sys.exit("binarize head not found")


    # 4i. parallel facet weights in binarize: two circumsphere centres and a few normalisations per
    #     facet, 87 M facets single-threaded upstream (30 s); computed in parallel into a table and
    #     the edges added in the same order with the same values (CHESHIRE_GPU_VOTE_LOG=1 recomputes
    #     them sequentially and compares).
    t = gfp.read_text(encoding="utf-8")
    old_loop = """    // fill u-v directed edges
    for (CellIndex ci = 0; ci < nbCells; ++ci)
    {
        for (VertexIndex k = 0; k < 4; ++k)
        {
            Facet fu(ci, k);
            Facet fv = _tetrahedralization.mirrorFacet(fu);
            if (_tetrahedralization.isInvalidOrInfiniteCell(fv.cellIndex))
            {
                continue;
            }

            float a1 = 0.0f;
            float a2 = 0.0f;
            if ((!_tetrahedralization.isInfiniteCell(fu.cellIndex)) && (!_tetrahedralization.isInfiniteCell(fv.cellIndex)))
            {
                // Score for each facet based on the quality of the topology
                a1 = _tetrahedralization.getFaceWeight(fu);
                a2 = _tetrahedralization.getFaceWeight(fv);
            }

            // In output of maxflow the cuts will become the surface.
            // High weight on some facets will avoid cutting them.
            float wFvFu = _cellsAttr[fu.cellIndex].gEdgeVisWeight[fu.localVertexIndex] * CONSTalphaVIS + a1 * CONSTalphaPHOTO;
            float wFuFv = _cellsAttr[fv.cellIndex].gEdgeVisWeight[fv.localVertexIndex] * CONSTalphaVIS + a2 * CONSTalphaPHOTO;

            maxFlowGraph.addEdge(fu.cellIndex, fv.cellIndex, wFuFv, wFvFu);
        }
    }
"""
    new_loop = """    // cheshire: the facet weights computed in parallel into a table (the same expressions per
    // facet), then the u-v edges added in upstream's order
    {
        struct FacetEdge { std::uint32_t fv; float wFuFv, wFvFu; };
        std::vector<FacetEdge> table(nbCells * 4);
        auto computeFacet = [&](CellIndex ci, VertexIndex k, FacetEdge& out) {
            Facet fu(ci, k);
            Facet fv = _tetrahedralization.mirrorFacet(fu);
            if (_tetrahedralization.isInvalidOrInfiniteCell(fv.cellIndex))
            {
                out.fv = 0xffffffffu; out.wFuFv = 0.0f; out.wFvFu = 0.0f;
                return;
            }
            float a1 = 0.0f;
            float a2 = 0.0f;
            if ((!_tetrahedralization.isInfiniteCell(fu.cellIndex)) && (!_tetrahedralization.isInfiniteCell(fv.cellIndex)))
            {
                // Score for each facet based on the quality of the topology
                a1 = _tetrahedralization.getFaceWeight(fu);
                a2 = _tetrahedralization.getFaceWeight(fv);
            }
            // In output of maxflow the cuts will become the surface.
            // High weight on some facets will avoid cutting them.
            out.fv = (std::uint32_t)fv.cellIndex;
            out.wFvFu = _cellsAttr[fu.cellIndex].gEdgeVisWeight[fu.localVertexIndex] * CONSTalphaVIS + a1 * CONSTalphaPHOTO;
            out.wFuFv = _cellsAttr[fv.cellIndex].gEdgeVisWeight[fv.localVertexIndex] * CONSTalphaVIS + a2 * CONSTalphaPHOTO;
        };
#pragma omp parallel for schedule(static)
        for (long long ci = 0; ci < (long long)nbCells; ++ci)
            for (VertexIndex k = 0; k < 4; ++k)
                computeFacet((CellIndex)ci, k, table[std::size_t(ci) * 4 + k]);
        if (::cheshire::env::flag("CHESHIRE_GPU_VOTE_LOG"))
        {
            std::size_t bad = 0;
            for (CellIndex ci = 0; ci < nbCells; ++ci)
                for (VertexIndex k = 0; k < 4; ++k)
                {
                    FacetEdge seq;
                    computeFacet(ci, k, seq);
                    const FacetEdge& par = table[std::size_t(ci) * 4 + k];
                    if (seq.fv != par.fv || seq.wFuFv != par.wFuFv || seq.wFvFu != par.wFvFu)
                        ++bad;
                }
            ALICEVISION_LOG_INFO("cheshire: facet weight check: " << nbCells * 4 << " facets, differing from the sequential computation: " << bad);
        }
        for (CellIndex ci = 0; ci < nbCells; ++ci)
            for (VertexIndex k = 0; k < 4; ++k)
            {
                const FacetEdge& e = table[std::size_t(ci) * 4 + k];
                if (e.fv == 0xffffffffu)
                    continue;
                maxFlowGraph.addEdge(ci, e.fv, e.wFuFv, e.wFvFu);
            }
    }
"""
    if old_loop in t:
        t = t.replace(old_loop, new_loop, 1)
        gfp.write_text(t, encoding="utf-8", newline=NL)
    elif "facet weight check" not in t:
        sys.exit("binarize edge loop not found")


    # 4j. DepthMapFilter depth-map cache: every neighbour depth map is decoded from EXR once per
    #     process instead of once per reference camera that lists it (about ten times); the values
    #     are the same bytes. CHESHIRE_FILTER_CACHE_MB caps it (default 4096, 0 disables).
    fz = AV / "src/aliceVision/fuseCut/Fuser.cpp"
    t = fz.read_text(encoding="utf-8")
    if "CheshireDepthMapCache" not in t:
        i = t.index(NL + "namespace aliceVision")   # after every include
        t = t[:i] + NL + """#include <memory>
#include <mutex>
#include <unordered_map>
namespace {
// cheshire: decoded neighbour depth maps shared across the reference cameras of this process
struct CheshireDepthMapCache
{
    struct Entry { std::shared_ptr<std::once_flag> once; std::shared_ptr<aliceVision::image::Image<float>> img; };
    std::mutex mutex;
    std::unordered_map<int, Entry> entries;
    std::size_t bytes = 0;
    std::size_t capBytes = 4096ull << 20;
    CheshireDepthMapCache()
    {
        capBytes = std::size_t(::cheshire::env::integer("CHESHIRE_FILTER_CACHE_MB", 4096)) << 20;
        if (capBytes == 0)
            ALICEVISION_LOG_INFO("cheshire: depth map filter cache: disabled by CHESHIRE_FILTER_CACHE_MB=0");
        else
            ALICEVISION_LOG_INFO("cheshire: depth map filter cache: cap " << (capBytes >> 20) << " MB (CHESHIRE_FILTER_CACHE_MB)");
    }
    std::shared_ptr<aliceVision::image::Image<float>> get(int tc, const aliceVision::mvsUtils::MultiViewParams& mp)
    {
        if (capBytes == 0)
        {
            auto img = std::make_shared<aliceVision::image::Image<float>>();
            aliceVision::mvsUtils::readMap(tc, mp, aliceVision::mvsUtils::EFileType::depthMap, *img);
            return img;
        }
        Entry e;
        {
            std::lock_guard<std::mutex> g(mutex);
            Entry& slot = entries[tc];
            if (!slot.once) { slot.once = std::make_shared<std::once_flag>(); slot.img = std::make_shared<aliceVision::image::Image<float>>(); }
            e = slot;
        }
        std::call_once(*e.once, [&] {
            aliceVision::mvsUtils::readMap(tc, mp, aliceVision::mvsUtils::EFileType::depthMap, *e.img);
            std::lock_guard<std::mutex> g(mutex);
            bytes += std::size_t(e.img->size()) * sizeof(float);
            if (bytes > capBytes)   // over budget: hand this one out but do not keep it
            {
                bytes -= std::size_t(e.img->size()) * sizeof(float);
                entries.erase(tc);
            }
        });
        return e.img;
    }
};
CheshireDepthMapCache& cheshireDepthMaps() { static CheshireDepthMapCache c; return c; }
}  // namespace
""" + t[i:]
        fz.write_text(t, encoding="utf-8", newline=NL)
    t = fz.read_text(encoding="utf-8")
    import re
    t2, n = re.subn(r"( +)image::Image<float> tcdepthMap;\n\1mvsUtils::readMap\(tc, _mp, mvsUtils::EFileType::depthMap, tcdepthMap\);\n",
                    lambda m: f"{m.group(1)}const std::shared_ptr<image::Image<float>> tcdepthMapPtr = cheshireDepthMaps().get(tc, _mp);  // cheshire\n{m.group(1)}image::Image<float>& tcdepthMap = *tcdepthMapPtr;\n", t)
    if n:
        fz.write_text(t2, encoding="utf-8", newline=NL)
    elif "cheshireDepthMaps().get" not in t:
        sys.exit("tc depth map reads not found in Fuser.cpp")


    # 4k. PrepareDenseScene: the per-image loop (read, exposure, undistort, EXR write) is pinned to
    #     three threads upstream; every image is independent, so run it on every core
    #     (CHESHIRE_PDS_THREADS overrides). Same bytes out.
    pds = AV / "src/software/pipeline/main_prepareDenseScene.cpp"
    t = pds.read_text(encoding="utf-8")
    if "CHESHIRE_PDS_THREADS" not in t:
        old = "#pragma omp parallel for num_threads(3)" + NL + "    for (int i = 0; i < viewIds.size(); ++i)" + NL
        if old not in t:
            sys.exit("prepareDenseScene loop not found")
        new = ("    // cheshire: one image per thread on every core (upstream: three threads); CHESHIRE_PDS_THREADS overrides" + NL
               + "    int cheshirePdsThreads = omp_get_max_threads();" + NL
               + "    cheshirePdsThreads = std::max(1, int(::cheshire::env::integer(\"CHESHIRE_PDS_THREADS\", cheshirePdsThreads)));" + NL
               + "#pragma omp parallel for num_threads(cheshirePdsThreads)" + NL + "    for (int i = 0; i < viewIds.size(); ++i)" + NL)
        t = t.replace(old, new, 1)
        i = t.index("#include")
        t = t[:i] + "#include <cstdlib>  // cheshire" + NL + "#include <algorithm>" + NL + t[i:]
        pds.write_text(t, encoding="utf-8", newline=NL)
    # the pairing scripts detect it from --help
    t = pds.read_text(encoding="utf-8")
    if "CHESHIRE_PDS_THREADS for the thread count" not in t:
        old_desc = 'CmdLine cmdline("AliceVision prepareDenseScene");'
        if old_desc not in t:
            sys.exit("prepareDenseScene description not found")
        t = t.replace(old_desc, 'CmdLine cmdline("AliceVision prepareDenseScene (cheshire: one image per thread on every core; CHESHIRE_PDS_THREADS for the thread count)");', 1)
        pds.write_text(t, encoding="utf-8", newline=NL)


    # 4l. The visibility passes' nearest-neighbour search on the GPU (hip/port/gpu_knn): nanoflann's
    #     tree copied node for node and walked on the device exactly as nanoflann walks it, every
    #     query of a pass answered from one snapshot of the coordinates, votes applied in pixel
    #     order (deterministic, where upstream's locked updates race with its own tree reads).
    #     CHESHIRE_GPU_VIS=0 keeps upstream, CHESHIRE_GPU_VIS_CHECK=1 compares every query.
    for f in ("knnGPU.hpp", "knnGPU.cu", "visibilitiesGPU.inc"):
        shutil.copy2(ROOT / "hip" / "port" / "gpu_knn" / f, gv_dst / f)
    t = fc.read_text(encoding="utf-8")
    if "gpu/knnGPU.cu" not in t:
        t = t.replace("gpu/maxflowGPU.hpp)", "gpu/maxflowGPU.hpp gpu/knnGPU.hpp)", 1)
        t = t.replace("gpu/maxflowGPU.cu)", "gpu/maxflowGPU.cu gpu/knnGPU.cu)", 1)
        t = t.replace("gpu/maxflowGPU.cu PROPERTIES LANGUAGE HIP)", "gpu/maxflowGPU.cu gpu/knnGPU.cu PROPERTIES LANGUAGE HIP)", 1)
        if t.count("gpu/knnGPU.cu") != 2:
            sys.exit("fuseCut CMake GPU source lists not found for knnGPU")
        fc.write_text(t, encoding="utf-8", newline=NL)
    pc = AV / "src/aliceVision/fuseCut/PointCloud.cpp"
    patch(pc, "#include <aliceVision/fuseCut/Kdtree.hpp>" + NL,
          '#ifdef ALICEVISION_HAVE_GPU_FILTER' + NL + '#include "aliceVision/fuseCut/gpu/knnGPU.hpp"  // cheshire' + NL
          + '#include <chrono>' + NL + '#include <future>' + NL + '#include <cstdint>' + NL + '#include <cstdlib>' + NL + '#include <limits>' + NL
          # the visibility pass's digest and CHECK comparison (visibilitiesGPU.inc). Not <cmath> or
          # <cstring>: step 4y adds those unconditionally, but only when the file does not already
          # name them, and naming them here, inside this #ifdef, would suppress its copies.
          + '#include <algorithm>' + NL + '#include <cstdio>' + NL + '#include <string>' + NL + '#endif' + NL)
    t = pc.read_text(encoding="utf-8")
    if "createVerticesWithVisibilitiesUpstream" not in t:
        old = "void createVerticesWithVisibilities(const StaticVector<int>& cams,"
        if t.count(old) != 1:
            sys.exit("createVerticesWithVisibilities definition not found once")
        t = t.replace(old, "void createVerticesWithVisibilitiesUpstream(const StaticVector<int>& cams,  // cheshire: gpu/visibilitiesGPU.inc keeps the name", 1)
        end = '    ALICEVISION_LOG_INFO("Visibilities created.");' + NL + "}" + NL
        if t.count(end) != 1:
            sys.exit("end of createVerticesWithVisibilities not found once")
        t = t.replace(end, end + '#include "aliceVision/fuseCut/gpu/visibilitiesGPU.inc"  // cheshire' + NL, 1)
        pc.write_text(t, encoding="utf-8", newline=NL)

    # 4n. Direct OBJ writer in Mesh::save (upstream builds an Assimp scene and exports through it:
    #     6.6 s for the 1.2 M-vertex engine bay mesh, single-threaded text formatting plus a scene
    #     copy). The same numbers are written the same way (float, 9 significant digits, y and z
    #     negated as upstream does, 1-based faces), without the scene: a fraction of a second.
    #     CHESHIRE_OBJ_ASSIMP=1 keeps upstream; CHESHIRE_OBJ_CHECK=1 also writes upstream's file
    #     next to it (<file>.assimp.obj) for comparison.
    mc = AV / "src/aliceVision/mesh/Mesh.cpp"
    patch(mc, '    ALICEVISION_LOG_INFO("Saving " << fileTypeStr << " mesh file using Assimp.");' + NL, r"""
    // cheshire: OBJ straight to the file (see scripts/apply_hip_patch.py, step 4n)
    static thread_local bool cheshireForceAssimp = false;
    if (fileType == EFileType::OBJ && !cheshireForceAssimp && !::cheshire::env::flag("CHESHIRE_OBJ_ASSIMP"))
    {
        ALICEVISION_LOG_INFO("Saving obj mesh file (cheshire direct writer): " << pts.size() << " vertices, " << tris.size() << " faces.");
        FILE* f = std::fopen(filepath.c_str(), "wb");
        if (f == nullptr)
            throw std::runtime_error("Cannot open mesh file for writing: " + filepath);
        std::vector<char> buf(1 << 22);
        std::size_t used = 0;
        auto flush = [&]() {
            if (used > 0)
            {
                std::fwrite(buf.data(), 1, used, f);
                used = 0;
            }
        };
        char line[160];
        int n = std::snprintf(line, sizeof(line), "# %zu vertex positions, %zu faces (cheshire)%c", pts.size(), tris.size(), 10);
        std::memcpy(buf.data(), line, n);
        used = n;
        for (const auto& p : pts)
        {
            const float x = p.x, y = -p.y, z = -p.z;
            n = std::snprintf(line, sizeof(line), "v %.9g %.9g %.9g%c", x, y, z, 10);
            if (used + n > buf.size()) flush();
            std::memcpy(buf.data() + used, line, n);
            used += n;
        }
        for (const auto& t : tris)
        {
            n = std::snprintf(line, sizeof(line), "f %d %d %d%c", t.v[0] + 1, t.v[1] + 1, t.v[2] + 1, 10);
            if (used + n > buf.size()) flush();
            std::memcpy(buf.data() + used, line, n);
            used += n;
        }
        flush();
        std::fclose(f);
        if (!::cheshire::env::flag("CHESHIRE_OBJ_CHECK"))
            return;
        ALICEVISION_LOG_INFO("cheshire: CHESHIRE_OBJ_CHECK: also writing " << filepath << ".assimp.obj through Assimp");
        cheshireForceAssimp = true;
        save(filepath + ".assimp.obj");
        cheshireForceAssimp = false;
        return;
    }
""")
    t = mc.read_text(encoding="utf-8")
    if "#include <cstdio>  // cheshire" not in t:
        i = t.index("#include")
        t = t[:i] + "#include <cstdio>  // cheshire" + NL + "#include <cstdlib>" + NL + "#include <cstring>" + NL + t[i:]
        mc.write_text(t, encoding="utf-8", newline=NL)

    # 4o. Mesh cleaner: MeshClean::cleanMesh(maxIters) runs three consistency tests before the loop
    #     and after every iteration (14 full passes over the mesh on the engine bay); they only emit
    #     debug-level log lines and never change state. Off unless CHESHIRE_MESHCLEAN_TESTS=1; the
    #     iteration timing is logged.
    mcl = AV / "src/aliceVision/mesh/MeshClean.cpp"
    t = mcl.read_text(encoding="utf-8")
    if "CHESHIRE_MESHCLEAN_TESTS" not in t:
        old = """int MeshClean::cleanMesh(int maxIters)
{
    testPtsNeighTrisSortedAsc();
    testEdgesNeighTris();
"""
        if t.count(old) != 1:
            sys.exit("MeshClean::cleanMesh(int) head not found")
        new = """int MeshClean::cleanMesh(int maxIters)
{
    // cheshire: the consistency tests only log at debug level and never change the mesh; they are
    // 14 full passes over the mesh per call. CHESHIRE_MESHCLEAN_TESTS=1 keeps them.
    const bool cheshireTests = ::cheshire::env::flag("CHESHIRE_MESHCLEAN_TESTS");
    if (cheshireTests)
    {
        testPtsNeighTrisSortedAsc();
        testEdgesNeighTris();
    }
"""
        t = t.replace(old, new, 1)
        old2 = """        nupd = cleanMesh();
        testPtsNeighTrisSortedAsc();
        testEdgesNeighTris();
        testPtsNeighPtsOrdered();
"""
        if t.count(old2) != 1:
            sys.exit("MeshClean::cleanMesh(int) loop not found")
        new2 = """        const auto cheshireT0 = std::chrono::steady_clock::now();
        nupd = cleanMesh();
        const double cheshireMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cheshireT0).count();
        ALICEVISION_LOG_INFO("cheshire: cleanMesh iteration " << iter << ": " << cheshireMs << " ms");
        if (cheshireTests)
        {
            testPtsNeighTrisSortedAsc();
            testEdgesNeighTris();
            testPtsNeighPtsOrdered();
        }
"""
        t = t.replace(old2, new2, 1)
        i = t.index("#include")
        t = t[:i] + "#include <cstdlib>  // cheshire" + NL + "#include <chrono>" + NL + t[i:]
        mcl.write_text(t, encoding="utf-8", newline=NL)

    # 4p. The dense point cloud stage (42 s of Meshing on the engine bay: 20 s reading depth maps,
    #     20 s building a nanoflann tree over all 61 M raw slots, 1 s of queries).
    #     (a) the load loop runs one camera per thread on every core instead of three cameras with a
    #         nested inner loop; every point already lands in a fixed preallocated slot, so the
    #         result does not change. CHESHIRE_FUSION_THREADS overrides.
    #     (b) filterByPixSize decides in ascending score order in rounds (one legitimate execution of
    #         upstream's racy loop, and the same answer whatever the thread count) over a tree built
    #         from the candidate points only. hip/port/fusion_filter/filterFusion.inc has the
    #         reasoning and the margin check that makes leaving the rest out exact.
    #         CHESHIRE_FILTER_OLD=1 keeps upstream, CHESHIRE_FILTER_CHECK=1 runs both and reports.
    shutil.copy2(ROOT / "hip" / "port" / "fusion_filter" / "filterFusion.inc", AV / "src/aliceVision/fuseCut/filterFusion.inc")
    pc = AV / "src/aliceVision/fuseCut/PointCloud.cpp"
    t = pc.read_text(encoding="utf-8")
    if "filterByPixSizeUpstream" not in t:
        old = "void filterByPixSize(const std::vector<Point3d>& verticesCoordsPrepare,"
        if t.count(old) != 1:
            sys.exit("filterByPixSize definition not found once")
        t = t.replace(old, "void filterByPixSizeUpstream(const std::vector<Point3d>& verticesCoordsPrepare,  // cheshire: filterFusion.inc keeps the name", 1)
        end = '    ALICEVISION_LOG_INFO("Filtering done.");' + NL + "}" + NL
        if t.count(end) != 1:
            sys.exit("end of filterByPixSize not found once")
        t = t.replace(end, end + '#include "aliceVision/fuseCut/filterFusion.inc"  // cheshire' + NL, 1)
        pc.write_text(t, encoding="utf-8", newline=NL)
    t = pc.read_text(encoding="utf-8")
    if "CHESHIRE_FUSION_THREADS" not in t:
        old = ("        omp_set_nested(1);" + NL
               + "#pragma omp parallel for num_threads(3)" + NL
               + "        for (int c = 0; c < cams.size(); c++)" + NL
               + "        {" + NL
               + "            image::Image<float> depthMap;" + NL)
        if t.count(old) != 1:
            sys.exit("dense point cloud load loop not found once")
        new = ("        // cheshire: one camera per thread on every core (upstream: three cameras at a time, each with a" + NL
               + "        // nested parallel loop over blocks). Every point lands in a fixed preallocated slot," + NL
               + "        // index = startIndex[c] + sy * sxMax + sx, so the values do not depend on the thread count." + NL
               + "        // CHESHIRE_FUSION_THREADS overrides; with one camera per thread the inner loop stays serial." + NL
               + "        int cheshireFusionThreads = omp_get_max_threads();" + NL
               + "        cheshireFusionThreads =" + NL
               + "            std::max(1, int(::cheshire::env::integer(\"CHESHIRE_FUSION_THREADS\", cheshireFusionThreads)));" + NL
               + "        ALICEVISION_LOG_INFO(\"cheshire: loading depth maps on \" << cheshireFusionThreads << \" threads.\");" + NL
               + "        omp_set_nested(cheshireFusionThreads > 1 ? 0 : 1);" + NL
               + "#pragma omp parallel for num_threads(cheshireFusionThreads)" + NL
               + "        for (int c = 0; c < cams.size(); c++)" + NL
               + "        {" + NL
               + "            image::Image<float> depthMap;" + NL)
        t = t.replace(old, new, 1)
        pc.write_text(t, encoding="utf-8", newline=NL)
    t = pc.read_text(encoding="utf-8")
    if "#include <string>  // cheshire" not in t:
        i = t.index("#include")
        t = t[:i] + "#include <string>  // cheshire" + NL + t[i:]
        pc.write_text(t, encoding="utf-8", newline=NL)

    # 4q. Grid helper points (PointCloud::addGridHelperPoints). Three things make the points differ
    #     from run to run: the generator is seeded from std::random_device whenever
    #     --seed is 0 (the default), one shared std::mt19937 is then drawn from inside an omp
    #     parallel region, so the order of the draws follows the scheduling (and concurrent calls to
    #     a generator are a data race), and the results are written into a std::vector<bool>, whose
    #     neighbouring elements share a word. The draws are now made in index order before the loop,
    #     which is the sequence a single thread produces, an unset seed uses a fixed value, and the
    #     flags are one byte each. A checksum of the points is logged so runs can be compared.
    #     CHESHIRE_GRID_RANDOM=1 restores random seeding, CHESHIRE_GRID_OLD=1 restores the shared
    #     generator (the torn-write fix stays either way).
    pc = AV / "src/aliceVision/fuseCut/PointCloud.cpp"
    t = pc.read_text(encoding="utf-8")
    if "CHESHIRE_GRID_RANDOM" not in t:
        old = ("    const unsigned int seed = (unsigned int)_mp.userParams.get<unsigned int>(\"delaunaycut.seed\", 0);" + NL
               + "    std::mt19937 generator(seed != 0 ? seed : std::random_device{}());" + NL)
        if t.count(old) != 1:
            sys.exit("addGridHelperPoints generator not found once")
        new = ("    const unsigned int seed = (unsigned int)_mp.userParams.get<unsigned int>(\"delaunaycut.seed\", 0);" + NL
               + "    // cheshire: an unset seed drew from std::random_device, so the helper points, and every" + NL
               + "    // mesh built on them, differed from run to run. A fixed value is used instead;" + NL
               + "    // --seed and CHESHIRE_GRID_RANDOM=1 both still ask for something else." + NL
               + "    const bool cheshireGridOld = ::cheshire::env::flag(\"CHESHIRE_GRID_OLD\");" + NL
               + "    const bool cheshireGridRandom = ::cheshire::env::flag(\"CHESHIRE_GRID_RANDOM\");" + NL
               + "    const unsigned int cheshireSeed = seed != 0 ? seed : (cheshireGridRandom ? std::random_device{}() : 1u);" + NL
               + "    std::mt19937 generator(cheshireSeed);" + NL)
        t = t.replace(old, new, 1)

        old = "    std::vector<bool> valid(gridVerticesCoords.size());" + NL
        if t.count(old) != 1:
            sys.exit("grid valid vector not found once")
        # neighbouring bits of a vector<bool> share a word, so the parallel writes below tear
        new = ("    std::vector<char> valid(gridVerticesCoords.size(), 0);  // cheshire: one byte each, the bits tore" + NL
               + "    // cheshire: the noise, drawn in index order before the loop. The loop below consumes three" + NL
               + "    // draws per grid vertex and visits the vertices in increasing index, so this is the sequence" + NL
               + "    // one thread produces; upstream drew from the shared generator inside the parallel region." + NL
               + "    std::vector<Point3d> cheshireNoise;" + NL
               + "    if (!cheshireGridOld)" + NL
               + "    {" + NL
               + "        cheshireNoise.resize(gridVerticesCoords.size());" + NL
               + "        for (std::size_t k = 0; k < cheshireNoise.size(); ++k)" + NL
               + "        {" + NL
               + "            const double nx = maxNoiseSize.x * rand();" + NL
               + "            const double ny = maxNoiseSize.y * rand();" + NL
               + "            const double nz = maxNoiseSize.z * rand();" + NL
               + "            cheshireNoise[k] = Point3d(nx, ny, nz);" + NL
               + "        }" + NL
               + "    }" + NL)
        t = t.replace(old, new, 1)

        old = "                const Point3d noise(maxNoiseSize.x * rand(), maxNoiseSize.y * rand(), maxNoiseSize.z * rand());" + NL
        if t.count(old) != 1:
            sys.exit("grid noise expression not found once")
        new = ("                const Point3d noise = cheshireGridOld" + NL
               + "                                        ? Point3d(maxNoiseSize.x * rand(), maxNoiseSize.y * rand(), maxNoiseSize.z * rand())" + NL
               + "                                        : cheshireNoise[i];  // cheshire" + NL)
        t = t.replace(old, new, 1)

        old = ("        _verticesCoords.push_back(gridVerticesCoords[i]);" + NL)
        if t.count(old) != 1:
            sys.exit("grid insert not found once")
        new = (old
               + "        {  // cheshire: a checksum of the points, so two runs can be compared" + NL
               + "            const unsigned char* bytes = reinterpret_cast<const unsigned char*>(gridVerticesCoords[i].m);" + NL
               + "            for (std::size_t b = 0; b < 3 * sizeof(double); ++b)" + NL
               + "                cheshireGridHash = (cheshireGridHash ^ (std::uint64_t)bytes[b]) * 1099511628211ull;" + NL
               + "        }" + NL)
        t = t.replace(old, new, 1)

        old = ("    _verticesAttr.reserve(_verticesAttr.size() + gridVerticesCoords.size());" + NL
               + "    int addedPoints = 0;" + NL)
        if t.count(old) != 1:
            sys.exit("grid addedPoints not found once")
        t = t.replace(old, old + "    std::uint64_t cheshireGridHash = 14695981039346656037ull;  // cheshire" + NL, 1)

        old = ('    ALICEVISION_LOG_WARNING("Add " << addedPoints << " new helper points for a 3D grid of "')
        if t.count(old) != 1:
            sys.exit("grid log not found once")
        new = ('    ALICEVISION_LOG_INFO("cheshire: grid helper points: seed " << cheshireSeed << ", " << addedPoints'
               + ' << " added, checksum " << std::hex << cheshireGridHash << std::dec);' + NL + old)
        t = t.replace(old, new, 1)
        pc.write_text(t, encoding="utf-8", newline=NL)

    # 4r. Checksums either side of the Delaunay tetrahedralisation. Two runs can produce the same
    #     number of cells with a different numbering, which changes every per-cell weight and the
    #     mesh that follows; these two lines say whether the input point order or geogram itself is
    #     responsible. Measured with them: the input is byte-identical on every run and the cells are
    #     not, and neither resetting geogram's generator nor disabling its threading changes that.
    #     Always logged: one pass over the vertices and the cells.
    tz = AV / "src/aliceVision/fuseCut/Tetrahedralization.cpp"
    t = tz.read_text(encoding="utf-8")
    if "cheshireTetraHash" not in t:
        old = "    tetrahedralization->set_vertices(_vertices.size(), _vertices.front().m);" + NL
        if t.count(old) != 1:
            sys.exit("set_vertices not found once")
        new = ("    // cheshire: geogram inserts the points in a biased randomised order, drawing from its own" + NL
               + "    // generator, so the same points came out as the same tetrahedra numbered differently on every" + NL
               + "    // run, and every per-cell weight and the mesh that follows moved with them. Resetting the" + NL
               + "    // generator fixes the insertion order. CHESHIRE_TETRA_RANDOM=1 restores geogram's own state." + NL
               + "    if (!::cheshire::env::flag(\"CHESHIRE_TETRA_RANDOM\"))" + NL
               + "    {" + NL
               + "        GEO::Numeric::random_reset();" + NL
               + "        if (::cheshire::env::flag(\"CHESHIRE_TETRA_SINGLE_THREAD\"))" + NL
               + "            GEO::Process::enable_multithreading(false);" + NL
               + "    }" + NL
               + "    // a checksum of the points handed to geogram, in order" + NL
               + "    auto cheshireTetraHash = [](const void* data, std::size_t bytes) {" + NL
               + "        const unsigned char* p = static_cast<const unsigned char*>(data);" + NL
               + "        std::uint64_t h = 14695981039346656037ull;" + NL
               + "        for (std::size_t i = 0; i < bytes; ++i)" + NL
               + "            h = (h ^ (std::uint64_t)p[i]) * 1099511628211ull;" + NL
               + "        return h;" + NL
               + "    };" + NL
               + "    ALICEVISION_LOG_INFO(\"cheshire: tetrahedralization input: \" << _vertices.size() << \" points, checksum \"" + NL
               + "                         << std::hex << cheshireTetraHash(_vertices.front().m, _vertices.size() * 3 * sizeof(double)) << std::dec);" + NL
               + old)
        t = t.replace(old, new, 1)
        old = "    //Remove geogram data" + NL
        if t.count(old) != 1:
            sys.exit("geogram teardown not found once")
        new = ("    // cheshire: and of the cells geogram produced, in order" + NL
               + "    ALICEVISION_LOG_INFO(\"cheshire: tetrahedralization output: \" << _mesh.size() << \" cells, checksum \"" + NL
               + "                         << std::hex << cheshireTetraHash(_mesh.data(), _mesh.size() * sizeof(Cell)) << std::dec);" + NL
               + old)
        t = t.replace(old, new, 1)
        tz.write_text(t, encoding="utf-8", newline=NL)

    # 4s. Per-pass timing of the graph-cut post-processing block (9.5 s of Meshing on the engine bay,
    #     and until now one opaque number). Six passes, each timed.
    ms = AV / "src/aliceVision/fuseCut/Mesher.cpp"
    t = ms.read_text(encoding="utf-8")
    if "cheshirePostMark" not in t:
        old = '    ALICEVISION_LOG_INFO("Graph cut post-processing.");' + NL
        if t.count(old) != 1:
            sys.exit("post-processing banner not found once")
        new = (old
               + "    // cheshire: each pass of this block timed separately" + NL
               + "    auto cheshirePostMark = std::chrono::steady_clock::now();" + NL
               + "    auto cheshirePostMs = [&cheshirePostMark]() {" + NL
               + "        const auto now = std::chrono::steady_clock::now();" + NL
               + "        const double ms = std::chrono::duration<double, std::milli>(now - cheshirePostMark).count();" + NL
               + "        cheshirePostMark = now;" + NL
               + "        return ms;" + NL
               + "    };" + NL)
        t = t.replace(old, new, 1)
        for call, label in (("    removeBubbles();", "removeBubbles"),
                            ("    removeDust(minSegmentSize);", "removeDust"),
                            ("    invertFullStatusForSmallLabels();", "invertFullStatusForSmallLabels"),
                            ("    cellsStatusFilteringBySolidAngleRatio(nbSolidAngleFilteringIterations, minSolidAngleRatio);", "solidAngleFiltering")):
            if t.count(call + NL) != 1:
                sys.exit("post-cut call not found once: " + label)
            t = t.replace(call + NL,
                          call + NL + '    ALICEVISION_LOG_INFO("cheshire: post-cut ' + label + ': " << cheshirePostMs() << " ms");' + NL, 1)
        # the camera-vertex freeing loop and the neighbour-inversion rounds are inline blocks
        old = "    removeDust(minSegmentSize);" + NL
        t = t.replace(old, '    ALICEVISION_LOG_INFO("cheshire: post-cut cameraCells: " << cheshirePostMs() << " ms");' + NL + old, 1)
        old = "    cellsStatusFilteringBySolidAngleRatio(nbSolidAngleFilteringIterations, minSolidAngleRatio);" + NL
        t = t.replace(old, '    ALICEVISION_LOG_INFO("cheshire: post-cut neighbourInversion: " << cheshirePostMs() << " ms");' + NL + old, 1)
        if "#include <chrono>" not in t:
            i = t.index("#include")
            t = t[:i] + "#include <chrono>  // cheshire" + NL + t[i:]
        ms.write_text(t, encoding="utf-8", newline=NL)

    # 4t. Two exact reductions in the post-cut block (8.4 s on the engine bay, measured per pass by
    #     step 4s: solid-angle filtering 3.3 s, the three segmentation passes 4.9 s together).
    #     (a) segmentFullOrFree colours a cell when it is pushed rather than when it is popped, so a
    #         cell enters the stack once instead of up to four times. The colouring is identical: the
    #         seed order is unchanged and a cell's colour is the one its component's seed carries.
    #     (b) cellsStatusFilteringBySolidAngleRatio stops heap-allocating inside its inner loop. It
    #         built a three-element std::vector per neighbouring cell per surface vertex, tens of
    #         millions of allocations per round, and a fresh facet vector per vertex. Same values,
    #         same order: a fixed array and one buffer reused across the vertex's cells.
    ms = AV / "src/aliceVision/fuseCut/Mesher.cpp"
    t = ms.read_text(encoding="utf-8")
    if "cheshireTriangle" not in t:
        old = ("            buff.push_back(ci);" + NL + NL
               + "            while (buff.size() > 0)" + NL
               + "            {" + NL
               + "                CellIndex tmp_ci = buff.pop();" + NL + NL
               + "                out_fullSegsColor[tmp_ci] = col;" + NL)
        if t.count(old) != 1:
            sys.exit("segmentFullOrFree flood fill not found once")
        new = ("            buff.push_back(ci);" + NL
               + "            out_fullSegsColor[ci] = col;  // cheshire: colour on push, so a cell enters the stack once" + NL + NL
               + "            while (buff.size() > 0)" + NL
               + "            {" + NL
               + "                CellIndex tmp_ci = buff.pop();" + NL)
        t = t.replace(old, new, 1)
        old = ("                    if ((!_tetrahedralization.isInfiniteCell(nci)) && (out_fullSegsColor[nci] == -1) && (_cellIsFull[nci] == full))" + NL
               + "                    {" + NL
               + "                        buff.push_back(nci);" + NL)
        if t.count(old) != 1:
            sys.exit("segmentFullOrFree neighbour push not found once")
        new = ("                    if ((!_tetrahedralization.isInfiniteCell(nci)) && (out_fullSegsColor[nci] == -1) && (_cellIsFull[nci] == full))" + NL
               + "                    {" + NL
               + "                        out_fullSegsColor[nci] = col;  // cheshire" + NL
               + "                        buff.push_back(nci);" + NL)
        t = t.replace(old, new, 1)

        old = ("            const std::vector<CellIndex>& neighboringCells = neighboringCellsPerVertex[vi];" + NL
               + "            std::vector<Facet> neighboringFacets;" + NL
               + "            neighboringFacets.reserve(neighboringCells.size());" + NL)
        if t.count(old) != 1:
            sys.exit("solid angle facet vector not found once")
        new = ("            const std::vector<CellIndex>& neighboringCells = neighboringCellsPerVertex[vi];" + NL
               + "            // cheshire: one buffer per thread, reused across vertices, instead of an allocation each" + NL
               + "            static thread_local std::vector<Facet> neighboringFacets;" + NL
               + "            neighboringFacets.clear();" + NL
               + "            neighboringFacets.reserve(neighboringCells.size());" + NL)
        t = t.replace(old, new, 1)

        old = ("                std::vector<VertexIndex> triangle;" + NL
               + "                triangle.reserve(3);" + NL)
        if t.count(old) != 1:
            sys.exit("solid angle triangle vector not found once")
        new = ("                // cheshire: this ran once per neighbouring cell of every surface vertex" + NL
               + "                VertexIndex cheshireTriangle[4];" + NL
               + "                std::size_t cheshireTriangleSize = 0;" + NL)
        t = t.replace(old, new, 1)
        old = ("                    if (currentVertex != vi)" + NL
               + "                        triangle.push_back(currentVertex);" + NL
               + "                    else" + NL)
        if t.count(old) != 1:
            sys.exit("triangle push_back not found once")
        new = ("                    if (currentVertex != vi)" + NL
               + "                    {" + NL
               + "                        if (cheshireTriangleSize < 4)  // cheshire" + NL
               + "                            cheshireTriangle[cheshireTriangleSize] = currentVertex;" + NL
               + "                        ++cheshireTriangleSize;" + NL
               + "                    }" + NL
               + "                    else" + NL)
        t = t.replace(old, new, 1)
        old = "                if (triangle.size() != 3)" + NL
        if t.count(old) != 1:
            sys.exit("triangle size test not found once")
        t = t.replace(old, "                if (cheshireTriangleSize != 3)" + NL, 1)
        for k in (0, 1, 2):
            old = "triangle[%d]" % k
            if t.count(old) != 1:
                sys.exit("triangle[%d] not found once" % k)
            t = t.replace(old, "cheshireTriangle[%d]" % k, 1)
        # CHESHIRE_SEGMENT_CHECK=1: recompute the segmentation the way upstream does (colour at pop,
        # so a cell can enter the stack up to four times) and require the same colours and count
        old = "    out_nsegments = col;" + NL + "}" + NL
        if t.count(old) != 1:
            sys.exit("segmentFullOrFree tail not found once")
        new = ("    out_nsegments = col;" + NL
               + "    if (::cheshire::env::flag(\"CHESHIRE_SEGMENT_CHECK\"))" + NL
               + "    {" + NL
               + "        // upstream's order: colour when the cell is popped" + NL
               + "        StaticVector<int> refColour;" + NL
               + "        refColour.reserve(_cellIsFull.size());" + NL
               + "        refColour.resize_with(_cellIsFull.size(), -1);" + NL
               + "        StaticVector<CellIndex> refBuff;" + NL
               + "        refBuff.reserve(_cellIsFull.size());" + NL
               + "        int refCol = 0;" + NL
               + "        for (CellIndex ci = 0; ci < _cellIsFull.size(); ++ci)" + NL
               + "        {" + NL
               + "            if ((!_tetrahedralization.isInfiniteCell(ci)) && (refColour[ci] == -1) && (_cellIsFull[ci] == full))" + NL
               + "            {" + NL
               + "                refBuff.resize(0);" + NL
               + "                refBuff.push_back(ci);" + NL
               + "                while (refBuff.size() > 0)" + NL
               + "                {" + NL
               + "                    CellIndex tci = refBuff.pop();" + NL
               + "                    refColour[tci] = refCol;" + NL
               + "                    for (int k = 0; k < 4; ++k)" + NL
               + "                    {" + NL
               + "                        const CellIndex nci = _tetrahedralization.cell_adjacent(tci, k);" + NL
               + "                        if (nci == GEO::NO_CELL)" + NL
               + "                            continue;" + NL
               + "                        if ((!_tetrahedralization.isInfiniteCell(nci)) && (refColour[nci] == -1) && (_cellIsFull[nci] == full))" + NL
               + "                            refBuff.push_back(nci);" + NL
               + "                    }" + NL
               + "                }" + NL
               + "                ++refCol;" + NL
               + "            }" + NL
               + "        }" + NL
               + "        std::size_t differing = 0;" + NL
               + "        for (CellIndex ci = 0; ci < _cellIsFull.size(); ++ci)" + NL
               + "            differing += (out_fullSegsColor[ci] != refColour[ci]) ? 1 : 0;" + NL
               + "        if (differing == 0 && refCol == col)" + NL
               + "            ALICEVISION_LOG_INFO(\"cheshire: segmentFullOrFree check: identical to upstream on all \"" + NL
               + "                                 << _cellIsFull.size() << \" cells (\" << col << \" segments)\");" + NL
               + "        else" + NL
               + "            ALICEVISION_LOG_WARNING(\"cheshire: segmentFullOrFree check: \" << differing << \" of \"" + NL
               + "                                    << _cellIsFull.size() << \" cells differ, segments \" << col << \" vs \" << refCol);" + NL
               + "    }" + NL
               + "}" + NL)
        t = t.replace(old, new, 1)
        ms.write_text(t, encoding="utf-8", newline=NL)

    # 4u. (dropped 2026-10-06) The 4-neighbour inversion count read as an int, where Mesher read it with get<bool>
    #     and ran one round whatever was asked for: upstream since AliceVision #2179 (develop f2447d4), so Mesher.cpp
    #     needs no edit for it, and CHESHIRE_INVERT_OLD and the per-round log lines went with the step.

    # 4v. GPU SIFT. PopSIFT's public headers include <cuda_runtime.h>, which resolves to this
    #     project's shim in depthMap/cuda/hip, and that pulls in <hip/hip_runtime.h>.
    #     ImageDescriber_SIFT_popSIFT.cpp is ordinary host C++, so the ROCm include directory is not
    #     on its path and the shim cannot be resolved. Hand it to the target that compiles the file.
    fc = AV / "src/aliceVision/feature/CMakeLists.txt"
    t = fc.read_text(encoding="utf-8")
    if "cheshire: GPU SIFT" not in t:
        old = "    target_link_libraries(aliceVision_feature PRIVATE PopSift::popsift)" + NL
        if t.count(old) != 1:
            sys.exit("PopSift link line not found once in feature/CMakeLists.txt")
        new = (old
               + "    # cheshire: GPU SIFT. PopSIFT's headers reach <cuda_runtime.h>, which is this project's" + NL
               + "    # shim, and that needs the HIP headers; this file is host C++, so add them here." + NL
               + "    if (DEFINED ENV{ROCM_PATH})" + NL
               + "        target_include_directories(aliceVision_feature PRIVATE \"$ENV{ROCM_PATH}/include\")" + NL
               + "        # and the runtime itself: the describer calls cudaDeviceReset()" + NL
               + "        if (WIN32)" + NL
               + "            target_link_libraries(aliceVision_feature PRIVATE \"$ENV{ROCM_PATH}/lib/amdhip64.lib\")" + NL
               + "        else()" + NL
               + "            # lib64 for a distribution's ROCm in /usr (Fedora, issue #9)" + NL
               + "            find_library(CHESHIRE_AMDHIP64 amdhip64 PATHS \"$ENV{ROCM_PATH}/lib\" \"$ENV{ROCM_PATH}/lib64\" NO_DEFAULT_PATH REQUIRED)" + NL
               + "            target_link_libraries(aliceVision_feature PRIVATE \"${CHESHIRE_AMDHIP64}\")" + NL
               + "        endif()" + NL
               + "    endif()" + NL)
        t = t.replace(old, new, 1)
        fc.write_text(t, encoding="utf-8", newline=NL)
    # 4v2. ...and PopSIFT's headers from the PopSIFT that is linked. vcpkg's dependency tree ships PopSIFT 0.10.0's
    #     headers in its common include directory, which reaches the compiler (-imsvc) ahead of the PopSift
    #     target's own, so the describer compiled against vcpkg's copy. While Cheshire built 0.10.0 too nothing
    #     showed; from the pin at bda4581 (scripts/apply_popsift_patch.py) popsift::Config has another layout
    #     (ScalingMode is gone), and a Config built on the stack from the old header and read by the new library
    #     is memory corruption. The target's own include directories go first.
    t = fc.read_text(encoding="utf-8")
    if "cheshire: PopSIFT's own headers" not in t:
        old = "    target_link_libraries(aliceVision_feature PRIVATE PopSift::popsift)" + NL
        if t.count(old) != 1:
            sys.exit("PopSift link line not found once in feature/CMakeLists.txt")
        new = (old
               + "    # cheshire: PopSIFT's own headers, ahead of the copy in the dependency tree's include directory" + NL
               + "    get_target_property(_cheshire_popsift_inc PopSift::popsift INTERFACE_INCLUDE_DIRECTORIES)" + NL
               + "    target_include_directories(aliceVision_feature BEFORE PRIVATE ${_cheshire_popsift_inc})" + NL)
        t = t.replace(old, new, 1)
        fc.write_text(t, encoding="utf-8", newline=NL)

    # 4w. AC-RANSAC's residual sort. Geometric filtering is 95 % of FeatureMatching's wall clock on
    #     the engine bay, and profiling AC-RANSAC put 48 % of that in one std::sort: the loop builds
    #     a std::pair<double,size_t> array per candidate model and sorts it so bestNFA can read the
    #     residuals in order. bestNFA reads e[k-1].first alone. The indices matter only when the
    #     model improves on minNFA, which is 72,381 of 278,454,716 sorts - 0.026 %.
    #
    #     So sort 8-byte keys on the common path and fall into the original pair sort on the rare
    #     one. Sorting the values alone gives the same value sequence as sorting the pairs, because
    #     pair ordering breaks ties by index and tied values are equal. The sort itself is a stable
    #     LSD radix over the double's bit pattern, valid because squared epipolar distances are
    #     non-negative; a sign bit anywhere falls back to std::sort.
    #
    #     Measured on the 107-photo engine bay, byte-identical match file: the sort phase 3437 s ->
    #     1035 s of CPU time and the stage 597 s -> 370 s. Iterations, sorts and improving models
    #     all came out identical, so the search followed the same path, not merely the same result.
    #     CHESHIRE_ACR_PAIRSORT=1 restores upstream's per-model pair sort.
    ac = AV / "src/aliceVision/robustEstimation/ACRansac.hpp"
    t = ac.read_text(encoding="utf-8")
    if "cheshireRadixSortResiduals" not in t:
        old = "#include <algorithm>" + NL
        if t.count(old) != 1:
            sys.exit("<algorithm> include not found once in ACRansac.hpp")
        t = t.replace(old, "#include <atomic>  // cheshire" + NL + "#include <bit>  // cheshire" + NL
                      + "#include <cstdint>  // cheshire" + NL + "#include <cstdio>  // cheshire" + NL
                      + "#include <cstdlib>  // cheshire" + NL + old, 1)

        old = ("/**" + NL + " * @brief Find best NFA and its index wrt square error threshold in e." + NL + " */" + NL)
        if t.count(old) != 1:
            sys.exit("bestNFA doc comment not found once")
        new = ("/**" + NL
               + " * @brief cheshire: sort squared residuals ascending, as their IEEE bit patterns." + NL
               + " *" + NL
               + " * A non-negative double orders the same as its bit pattern read as a uint64_t, so a stable" + NL
               + " * LSD radix over the eight bytes sorts the values with no comparisons and no branches to" + NL
               + " * mispredict. Byte positions where every key agrees are skipped, which covers most of the" + NL
               + " * exponent for a typical residual spread." + NL
               + " *" + NL
               + " * Anything the bit-pattern order cannot represent goes to std::sort instead: a negative" + NL
               + " * value, -0.0 or a NaN, all of which have a key above 0x7FF0000000000000 (+inf is exactly" + NL
               + " * equal to it and orders correctly). NaN is the one that matters. It breaks the strict weak" + NL
               + " * ordering std::sort requires, so upstream's order on such an array is unspecified - but it" + NL
               + " * is what upstream produces, and reproducing it is the point. Geometric filtering never sees" + NL
               + " * one (4.7 M residuals, zero non-finite); SfM's relative pose does, through" + NL
               + " * RelativePoseKernel_K, which builds F from E and can divide by a zero squaredNorm." + NL
               + " */" + NL
               + "/// cheshire: how many arrays went to std::sort instead. CHESHIRE_ACR_NANLOG=1 reports it." + NL
               + "struct CheshireAcrDeferred" + NL
               + "{" + NL
               + "    std::atomic<long long> n{0};" + NL
               + "    ~CheshireAcrDeferred()" + NL
               + "    {" + NL
               + "        if (::cheshire::env::flag(\"CHESHIRE_ACR_NANLOG\") && n.load())" + NL
               + "            std::fprintf(stderr, \"[cheshire acransac] %lld residual arrays deferred to std::sort\\n\", n.load());" + NL
               + "    }" + NL
               + "};" + NL
               + "inline std::atomic<long long>& cheshireAcrDeferred() { static CheshireAcrDeferred d; return d.n; }" + NL
               + NL
               + "inline void cheshireRadixSortResiduals(std::vector<std::uint64_t>& keys, std::vector<std::uint64_t>& scratch)" + NL
               + "{" + NL
               + "    const std::size_t n = keys.size();" + NL
               + "    if (n < 2)" + NL
               + "        return;" + NL
               + NL
               + "    std::uint64_t* a = keys.data();" + NL
               + "    std::uint32_t hist[8][256] = {};" + NL
               + "    bool defer = false;" + NL
               + "    for (std::size_t i = 0; i < n; ++i)" + NL
               + "    {" + NL
               + "        const std::uint64_t k = a[i];" + NL
               + "        defer |= (k > 0x7FF0000000000000ULL);  // negative, -0.0 or NaN" + NL
               + "        for (int p = 0; p < 8; ++p)" + NL
               + "            ++hist[p][(k >> (p * 8)) & 0xFF];" + NL
               + "    }" + NL
               + NL
               + "    if (defer)" + NL
               + "    {" + NL
               + "        cheshireAcrDeferred().fetch_add(1, std::memory_order_relaxed);" + NL
               + "        std::sort(keys.begin(), keys.end(), [](std::uint64_t x, std::uint64_t y) {" + NL
               + "            return std::bit_cast<double>(x) < std::bit_cast<double>(y);" + NL
               + "        });" + NL
               + "        return;" + NL
               + "    }" + NL
               + NL
               + "    scratch.resize(n);" + NL
               + "    std::uint64_t* b = scratch.data();" + NL
               + "    for (int p = 0; p < 8; ++p)" + NL
               + "    {" + NL
               + "        if (hist[p][(a[0] >> (p * 8)) & 0xFF] == n)  // every key agrees: the pass is the identity" + NL
               + "            continue;" + NL
               + NL
               + "        std::uint32_t off[256];" + NL
               + "        std::uint32_t sum = 0;" + NL
               + "        for (int d = 0; d < 256; ++d)" + NL
               + "        {" + NL
               + "            off[d] = sum;" + NL
               + "            sum += hist[p][d];" + NL
               + "        }" + NL
               + "        for (std::size_t i = 0; i < n; ++i)" + NL
               + "        {" + NL
               + "            const std::uint64_t k = a[i];" + NL
               + "            b[off[(k >> (p * 8)) & 0xFF]++] = k;" + NL
               + "        }" + NL
               + "        std::swap(a, b);" + NL
               + "    }" + NL
               + "    if (a != keys.data())" + NL
               + "        std::copy(a, a + n, keys.data());" + NL
               + "}" + NL
               + NL
               + "/// cheshire: residual of a sorted entry, whether it carries its index or is a bare key." + NL
               + "inline double acrResidual(const ErrorIndex& e) { return e.first; }" + NL
               + "inline double acrResidual(std::uint64_t e) { return std::bit_cast<double>(e); }" + NL
               + NL
               + old)
        t = t.replace(old, new, 1)

        # bestNFA reads through acrResidual, so it takes either array
        old = ("inline ErrorIndex bestNFA(int startIndex,  // number of point required for estimation" + NL
               + "                          double logalpha0," + NL
               + "                          const std::vector<ErrorIndex>& e," + NL)
        if t.count(old) != 1:
            sys.exit("bestNFA signature not found once")
        t = t.replace(old,
                      "template<typename ResidualT>  // cheshire: ErrorIndex, or a bare residual key" + NL
                      + "inline ErrorIndex bestNFA(int startIndex,  // number of point required for estimation" + NL
                      + "                          double logalpha0," + NL
                      + "                          const std::vector<ResidualT>& e," + NL, 1)

        old = ("    for (size_t k = startIndex + 1; k <= n && e[k - 1].first <= maxThreshold; ++k)" + NL
               + "    {" + NL
               + "        double squaredResidual = e[k - 1].first;" + NL)
        if t.count(old) != 1:
            sys.exit("bestNFA loop not found once")
        t = t.replace(old,
                      "    for (size_t k = startIndex + 1; k <= n && acrResidual(e[k - 1]) <= maxThreshold; ++k)" + NL
                      + "    {" + NL
                      + "        double squaredResidual = acrResidual(e[k - 1]);" + NL, 1)

        old = ("    std::vector<ErrorIndex> vec_residuals(nData);  // [residual,index]" + NL
               + "    std::vector<double> vec_residuals_(nData);" + NL)
        if t.count(old) != 1:
            sys.exit("residual buffers not found once")
        t = t.replace(old,
                      "    std::vector<ErrorIndex> vec_residuals(nData);  // [residual,index], cheshire: only for a better model" + NL
                      + "    std::vector<double> vec_residuals_(nData);" + NL
                      + "    // cheshire: residual bits, sorted for every model; see cheshireRadixSortResiduals" + NL
                      + "    std::vector<std::uint64_t> vec_keys(nData), vec_keysScratch;" + NL
                      + "    const bool cheshirePairSort = ::cheshire::env::flag(\"CHESHIRE_ACR_PAIRSORT\");" + NL, 1)

        # the common path
        old = ("                for (size_t i = 0; i < nData; ++i)" + NL
               + "                {" + NL
               + "                    const double error = vec_residuals_[i];" + NL
               + "                    vec_residuals[i] = ErrorIndex(error, i);" + NL
               + "                }" + NL
               + "                std::sort(vec_residuals.begin(), vec_residuals.end());" + NL
               + NL
               + "                // Most meaningful discrimination inliers/outliers" + NL
               + "                const ErrorIndex best =" + NL
               + "                  bestNFA(sizeSample, kernel.logalpha0(), vec_residuals, loge0, maxThreshold, vec_logc_n, vec_logc_k, kernel.errorVectorDimension());" + NL)
        if t.count(old) != 1:
            sys.exit("residual ordering block not found once")
        new = ("                // cheshire: bestNFA reads residuals only, so sort 8-byte keys rather than" + NL
               + "                // (residual, index) pairs. The value sequence is the same either way." + NL
               + "                ErrorIndex best;" + NL
               + "                if (cheshirePairSort)" + NL
               + "                {" + NL
               + "                    for (size_t i = 0; i < nData; ++i)" + NL
               + "                    {" + NL
               + "                        const double error = vec_residuals_[i];" + NL
               + "                        vec_residuals[i] = ErrorIndex(error, i);" + NL
               + "                    }" + NL
               + "                    std::sort(vec_residuals.begin(), vec_residuals.end());" + NL
               + "                    best = bestNFA(sizeSample, kernel.logalpha0(), vec_residuals, loge0, maxThreshold, vec_logc_n, vec_logc_k, kernel.errorVectorDimension());" + NL
               + "                }" + NL
               + "                else" + NL
               + "                {" + NL
               + "                    for (size_t i = 0; i < nData; ++i)" + NL
               + "                        vec_keys[i] = std::bit_cast<std::uint64_t>(vec_residuals_[i]);" + NL
               + "                    cheshireRadixSortResiduals(vec_keys, vec_keysScratch);" + NL
               + "                    // Most meaningful discrimination inliers/outliers" + NL
               + "                    best = bestNFA(sizeSample, kernel.logalpha0(), vec_keys, loge0, maxThreshold, vec_logc_n, vec_logc_k, kernel.errorVectorDimension());" + NL
               + "                }" + NL)
        t = t.replace(old, new, 1)

        # the rare path: the inlier indices have to come out in (residual, index) order
        old = ("                    // A better model was found" + NL
               + "                    better = true;" + NL)
        if t.count(old) != 1:
            sys.exit("better-model branch not found once")
        new = ("                    // A better model was found" + NL
               + "                    // cheshire: the inlier indices below have to come out in (residual, index)" + NL
               + "                    // order, which the key sort does not carry. Pay for the pair sort here, on" + NL
               + "                    // the 0.026 % of models that reach this branch." + NL
               + "                    if (!cheshirePairSort)" + NL
               + "                    {" + NL
               + "                        for (size_t i = 0; i < nData; ++i)" + NL
               + "                            vec_residuals[i] = ErrorIndex(vec_residuals_[i], i);" + NL
               + "                        std::sort(vec_residuals.begin(), vec_residuals.end());" + NL
               + "                    }" + NL
               + "                    better = true;" + NL)
        t = t.replace(old, new, 1)
        ac.write_text(t, encoding="utf-8", newline=NL)

    # 4x. The residual loop itself. PointFittingKernel::errors() calls the virtual error() once per
    #     correspondence, which stops the compiler inlining a ~15-flop epipolar distance and stops it
    #     vectorising the loop. RelativePoseKernel does not override error(), so going straight to the
    #     estimator is the same arithmetic in the same order: 558 s -> 383 s of CPU time on the engine
    #     bay, match file unchanged.
    rp = AV / "src/aliceVision/multiview/RelativePoseKernel.hpp"
    t = rp.read_text(encoding="utf-8")
    if "cheshire: the inherited errors()" not in t:
        old = ("    double logalpha0() const override { return _logalpha0; }" + NL
               + "    double errorVectorDimension() const override { return (_pointToLine) ? 1.0 : 2.0; }" + NL)
        if t.count(old) != 1:
            sys.exit("RelativePoseKernel accessors not found once")
        new = ("    // cheshire: the inherited errors() calls the virtual error() once per correspondence," + NL
               + "    // which stops the compiler inlining a ~15-flop functor and stops it vectorising the" + NL
               + "    // loop. This class does not override error(), so going straight to the estimator is the" + NL
               + "    // same arithmetic." + NL
               + "    void errors(const ModelT_& model, std::vector<double>& errors) const override" + NL
               + "    {" + NL
               + "        const std::size_t n = PFRansacKernel::PFKernel::_x1.cols();" + NL
               + "        errors.resize(n);" + NL
               + "        for (std::size_t i = 0; i < n; ++i)" + NL
               + "            errors[i] = PFRansacKernel::PFKernel::_errorEstimator.error(" + NL
               + "              model, PFRansacKernel::PFKernel::_x1.col(i), PFRansacKernel::PFKernel::_x2.col(i));" + NL
               + "    }" + NL
               + NL
               + old)
        t = t.replace(old, new, 1)
        rp.write_text(t, encoding="utf-8", newline=NL)

    # 4y. The similarity-map gaussian of point-cloud fusion, on the GPU. Profiling the block it sits
    #     in (CHESHIRE_FUSION_PROFILE=1) put 108.7 of 180.8 thread-seconds there - 60 %, against 65.5
    #     for all three EXR reads together, in a block named "Load depth maps and add points". OIIO's
    #     ImageBufAlgo::convolve does not exploit separability, so it is 121 taps per pixel over
    #     2016x1134 maps, 107 times, and at twelve threads it is memory bound: 0.144 s isolated
    #     against about 1.0 thread-second in the pipeline. See hip/port/gpu_blur/simBlurGPU.hpp for
    #     what had to be matched to reproduce OIIO's output. CHESHIRE_GPU_BLUR=0 keeps OIIO.
    gb_dst = AV / "src/aliceVision/fuseCut/gpu"
    gb_dst.mkdir(parents=True, exist_ok=True)
    for f in ("simBlurGPU.hpp", "simBlurGPU.cu"):
        shutil.copy2(ROOT / "hip" / "port" / "gpu_blur" / f, gb_dst / f)

    # the weights OIIO builds, exposed so fuseCut can reproduce the convolution without OIIO
    ia = AV / "src/aliceVision/image/imageAlgo.hpp"
    t = ia.read_text(encoding="utf-8")
    if "gaussianKernelWeights" not in t:
        old = "void convolveImage(const image::Image<float>& inBuffer," + NL
        if t.count(old) != 1:
            sys.exit("convolveImage(float) declaration not found once in imageAlgo.hpp")
        new = ("// cheshire: the weights OIIO's make_kernel produces, so a caller can reproduce" + NL
               + "// convolveImage on another device without depending on OpenImageIO. The origin is" + NL
               + "// relative to the output pixel and is negative, as OIIO centres the kernel." + NL
               + "void gaussianKernelWeights(float kernelWidth," + NL
               + "                           float kernelHeight," + NL
               + "                           std::vector<float>& weights," + NL
               + "                           int& kw," + NL
               + "                           int& kh," + NL
               + "                           int& kx0," + NL
               + "                           int& ky0);" + NL
               + NL
               + old)
        t = t.replace(old, new, 1)
        if "#include <vector>" not in t:
            t = t.replace("#pragma once" + NL, "#pragma once" + NL + "#include <vector>  // cheshire" + NL, 1)
        ia.write_text(t, encoding="utf-8", newline=NL)

    ic = AV / "src/aliceVision/image/imageAlgo.cpp"
    t = ic.read_text(encoding="utf-8")
    if "gaussianKernelWeights" not in t:
        old = "void convolveImage(const image::Image<unsigned char>& inBuffer," + NL
        if t.count(old) != 1:
            sys.exit("convolveImage(uchar) definition not found once in imageAlgo.cpp")
        new = ("// cheshire: see the header." + NL
               + "void gaussianKernelWeights(float kernelWidth, float kernelHeight," + NL
               + "                           std::vector<float>& weights, int& kw, int& kh, int& kx0, int& ky0)" + NL
               + "{" + NL
               + "    oiio::ImageBuf K = oiio::ImageBufAlgo::make_kernel(\"gaussian\", kernelWidth, kernelHeight);" + NL
               + "    const oiio::ImageSpec& s = K.spec();" + NL
               + "    kw = s.width;" + NL
               + "    kh = s.height;" + NL
               + "    kx0 = s.x;" + NL
               + "    ky0 = s.y;" + NL
               + "    weights.resize(static_cast<std::size_t>(kw) * kh);" + NL
               + "    K.get_pixels(oiio::ROI(kx0, kx0 + kw, ky0, ky0 + kh, 0, 1, 0, 1), oiio::TypeDesc::FLOAT, weights.data());" + NL
               + "}" + NL
               + NL
               + old)
        t = t.replace(old, new, 1)
        ic.write_text(t, encoding="utf-8", newline=NL)

    # fuseCut builds the new device source alongside the existing ones
    fc = AV / "src/aliceVision/fuseCut/CMakeLists.txt"
    t = fc.read_text(encoding="utf-8")
    if "simBlurGPU" not in t:
        # earlier steps append their own sources to these lists, so add to whatever is there rather
        # than matching a fixed set: insert before the closing paren of each line.
        def appendTo(text, prefix, item, before=")"):
            i = text.index(prefix)
            j = text.index(before, i)
            return text[:j] + " " + item + text[j:]

        # the properties line ends with "... PROPERTIES LANGUAGE HIP)", so the file goes before the
        # keyword, not before the paren
        for prefix, item, before in (("    list(APPEND fuseCut_files_headers gpu/", "gpu/simBlurGPU.hpp", ")"),
                                     ("    list(APPEND fuseCut_files_sources gpu/", "gpu/simBlurGPU.cu", ")"),
                                     ("        set_source_files_properties(gpu/", "gpu/simBlurGPU.cu", " PROPERTIES")):
            if prefix not in t:
                sys.exit(f"fuseCut CMake line not found: {prefix.strip()}")
            t = appendTo(t, prefix, item, before)
        fc.write_text(t, encoding="utf-8", newline=NL)

    # and the call site
    pc = AV / "src/aliceVision/fuseCut/PointCloud.cpp"
    t = pc.read_text(encoding="utf-8")
    if "simBlurGPU.hpp" not in t:
        old = '#include "aliceVision/fuseCut/gpu/knnGPU.hpp"  // cheshire' + NL
        if t.count(old) != 1:
            sys.exit("knnGPU include not found once in PointCloud.cpp")
        t = t.replace(old, old + '#include "aliceVision/fuseCut/gpu/simBlurGPU.hpp"  // cheshire' + NL, 1)

        # build the kernel once: simGaussianSizeInit does not change between cameras
        old = '        ALICEVISION_LOG_INFO("cheshire: loading depth maps on " << cheshireFusionThreads << " threads.");' + NL
        if t.count(old) != 1:
            sys.exit("fusion thread log line not found once")
        new = (old
               + "        // cheshire: the gaussian below is 60 % of this block. Take the weights OIIO would" + NL
               + "        // build, once, and let the device apply them; CHESHIRE_GPU_BLUR=0 keeps OIIO." + NL
               + "        std::vector<float> chBlurKern;" + NL
               + "        int chBlurKw = 0, chBlurKh = 0, chBlurKx0 = 0, chBlurKy0 = 0;" + NL
               + "        const bool chBlurGpu = gpu::blurAvailable();" + NL
               + "        // CHESHIRE_GPU_BLUR_CHECK=1 also runs OIIO and reports how far apart they were." + NL
               + "        const bool chBlurCheck = ::cheshire::env::flag(\"CHESHIRE_GPU_BLUR_CHECK\");" + NL
               + "        std::atomic<long long> chBlurPix{0}, chBlurDiff{0};" + NL
               + "        double chBlurWorst = 0.0;" + NL
               + "        if (chBlurGpu)" + NL
               + "            imageAlgo::gaussianKernelWeights(params.simGaussianSizeInit, params.simGaussianSizeInit," + NL
               + "                                             chBlurKern, chBlurKw, chBlurKh, chBlurKx0, chBlurKy0);" + NL)
        t = t.replace(old, new, 1)

        old = ("                    image::Image<float> simMapTmp;" + NL
               + "                    imageAlgo::convolveImage(simMap, simMapTmp, \"gaussian\", params.simGaussianSizeInit, params.simGaussianSizeInit);" + NL
               + "                    simMap.swap(simMapTmp);" + NL)
        if t.count(old) != 1:
            sys.exit("sim map convolution not found once")
        new = ("                    image::Image<float> simMapTmp;" + NL
               + "                    bool chBlurred = false;" + NL
               + "                    if (chBlurGpu)" + NL
               + "                    {" + NL
               + "                        simMapTmp.resize(simMap.width(), simMap.height());" + NL
               + "                        chBlurred = gpu::blurGaussian(simMap.data(), simMapTmp.data()," + NL
               + "                                                      simMap.width(), simMap.height()," + NL
               + "                                                      chBlurKern.data(), chBlurKw, chBlurKh," + NL
               + "                                                      chBlurKx0, chBlurKy0);" + NL
               + "                    }" + NL
               + "                    if (!chBlurred)" + NL
               + "                        imageAlgo::convolveImage(simMap, simMapTmp, \"gaussian\", params.simGaussianSizeInit, params.simGaussianSizeInit);" + NL
               + "                    else if (chBlurCheck)" + NL
               + "                    {" + NL
               + "                        image::Image<float> chRef;" + NL
               + "                        imageAlgo::convolveImage(simMap, chRef, \"gaussian\", params.simGaussianSizeInit, params.simGaussianSizeInit);" + NL
               + "                        const std::size_t nPix = static_cast<std::size_t>(simMap.width()) * simMap.height();" + NL
               + "                        long long diff = 0;" + NL
               + "                        double worst = 0.0;" + NL
               + "                        for (std::size_t i = 0; i < nPix; ++i)" + NL
               + "                        {" + NL
               + "                            const float g = simMapTmp(i), o = chRef(i);" + NL
               + "                            if (std::memcmp(&g, &o, sizeof(float)) != 0)" + NL
               + "                            {" + NL
               + "                                ++diff;" + NL
               + "                                worst = std::max(worst, std::fabs((double)g - (double)o));" + NL
               + "                            }" + NL
               + "                        }" + NL
               + "                        chBlurPix.fetch_add((long long)nPix, std::memory_order_relaxed);" + NL
               + "                        chBlurDiff.fetch_add(diff, std::memory_order_relaxed);" + NL
               + "                        _Pragma(\"omp critical(cheshireBlurCheck)\")" + NL
               + "                        chBlurWorst = std::max(chBlurWorst, worst);" + NL
               + "                    }" + NL
               + "                    simMap.swap(simMapTmp);" + NL)
        t = t.replace(old, new, 1)

        old = "        omp_set_nested(0);" + NL
        if t.count(old) != 1:
            sys.exit("fusion block tail not found once")
        new = (old
               + "        if (chBlurCheck && chBlurPix.load() > 0)" + NL
               + "            ALICEVISION_LOG_INFO(\"cheshire: sim blur check: \" << chBlurDiff.load() << \" of \""
               + " << chBlurPix.load()" + NL
               + "                                 << \" pixels differ from OIIO, worst \" << chBlurWorst);" + NL)
        t = t.replace(old, new, 1)

        for inc in ("#include <atomic>", "#include <cstring>", "#include <cmath>"):
            if inc not in t:
                t = t.replace("#include <thread>  // cheshire" + NL,
                              "#include <thread>  // cheshire" + NL + inc + "  // cheshire" + NL, 1)
        pc.write_text(t, encoding="utf-8", newline=NL)

    # 4z. The chart packer. Texturing's Basic UV unwrap is 14 s, of which 6.28 s is
    #     createTextureAtlases: ChartRect::insert descends the whole tree for every chart, and
    #     occupied leaves return nullptr but are still visited, so each of 69,565 inserts re-walks
    #     thousands of full nodes. That is O(n^2) and about 90 us per insert for a tree descent.
    #
    #     Each node now carries the largest free extent anywhere beneath it, so the descent skips
    #     branches that provably cannot hold the chart. It is an upper bound - every free rectangle
    #     below has width <= maxFreeW and height <= maxFreeH - so no branch that could have fitted is
    #     ever skipped, and the same leaves are visited in the same depth-first order otherwise. The
    #     first fit is therefore the same one: createTextureAtlases 6.28 s -> 0.655 s, UVAtlas 14.01 s
    #     -> 9.20 s, and the 231 MB texturedMesh.obj is byte for byte the one upstream produces.
    uh = AV / "src/aliceVision/mesh/UVAtlas.hpp"
    t = uh.read_text(encoding="utf-8")
    if "maxFreeW" not in t:
        old = ("        Pixel LU;" + NL + "        Pixel RD;" + NL
               + "        void clear();" + NL
               + "        ChartRect* insert(Chart& chart, size_t gutter);" + NL)
        if t.count(old) != 1:
            sys.exit("ChartRect members not found once in UVAtlas.hpp")
        new = ("        Pixel LU;" + NL + "        Pixel RD;" + NL
               + "        // cheshire: the largest free extent anywhere in this subtree. insert() walked the" + NL
               + "        // whole tree for every chart, visiting thousands of already-full leaves, which is" + NL
               + "        // O(n^2) over 69,565 charts. These bound every free rectangle below, so a chart" + NL
               + "        // bigger than either cannot fit in any of them and the branch can be skipped. The" + NL
               + "        // same leaves are visited in the same order otherwise, so the packing is unchanged." + NL
               + "        std::size_t maxFreeW = 0;" + NL
               + "        std::size_t maxFreeH = 0;" + NL
               + "        void clear();" + NL
               + "        void refreshFree();" + NL
               + "        ChartRect* insert(Chart& chart, size_t gutter);" + NL)
        uh.write_text(t.replace(old, new, 1), encoding="utf-8", newline=NL)

    uc = AV / "src/aliceVision/mesh/UVAtlas.cpp"
    t = uc.read_text(encoding="utf-8")
    if "refreshFree" not in t:
        anchor = "UVAtlas::ChartRect* UVAtlas::ChartRect::insert(Chart& chart, size_t gutter)" + NL + "{" + NL
        if t.count(anchor) != 1:
            sys.exit("ChartRect::insert not found once")
        t = t.replace(anchor,
                      "// cheshire: recompute this node's bound from its children, or from itself when a leaf." + NL
                      + "void UVAtlas::ChartRect::refreshFree()" + NL
                      + "{" + NL
                      + "    if (child[0] || child[1])" + NL
                      + "    {" + NL
                      + "        maxFreeW = 0;" + NL
                      + "        maxFreeH = 0;" + NL
                      + "        for (ChartRect* ch : child)" + NL
                      + "            if (ch)" + NL
                      + "            {" + NL
                      + "                maxFreeW = std::max(maxFreeW, ch->maxFreeW);" + NL
                      + "                maxFreeH = std::max(maxFreeH, ch->maxFreeH);" + NL
                      + "            }" + NL
                      + "    }" + NL
                      + "    else" + NL
                      + "    {" + NL
                      + "        maxFreeW = c ? 0 : (std::size_t)(RD.x - LU.x);" + NL
                      + "        maxFreeH = c ? 0 : (std::size_t)(RD.y - LU.y);" + NL
                      + "    }" + NL
                      + "}" + NL + NL
                      + anchor, 1)

        old = ("    if (child[0] || child[1])  // not a leaf" + NL
               + "    {" + NL
               + "        if (child[0])" + NL
               + "            if (ChartRect* rect = child[0]->insert(chart, gutter))" + NL
               + "                return rect;" + NL
               + "        if (child[1])" + NL
               + "            if (ChartRect* rect = child[1]->insert(chart, gutter))" + NL
               + "                return rect;" + NL
               + "        return nullptr;" + NL
               + "    }" + NL)
        if t.count(old) != 1:
            sys.exit("insert descent not found once")
        new = ("    // cheshire: nothing below is big enough, so do not walk it" + NL
               + "    if (chart.targetWidth() + gutter * 2 > maxFreeW || chart.targetHeight() + gutter * 2 > maxFreeH)" + NL
               + "        return nullptr;" + NL + NL
               + "    if (child[0] || child[1])  // not a leaf" + NL
               + "    {" + NL
               + "        if (child[0])" + NL
               + "            if (ChartRect* rect = child[0]->insert(chart, gutter))" + NL
               + "            {" + NL
               + "                refreshFree();" + NL
               + "                return rect;" + NL
               + "            }" + NL
               + "        if (child[1])" + NL
               + "            if (ChartRect* rect = child[1]->insert(chart, gutter))" + NL
               + "            {" + NL
               + "                refreshFree();" + NL
               + "                return rect;" + NL
               + "            }" + NL
               + "        return nullptr;" + NL
               + "    }" + NL)
        t = t.replace(old, new, 1)

        old = ("        // insert chart" + NL + "        c = &chart;" + NL + "        return this;" + NL)
        if t.count(old) != 1:
            sys.exit("insert tail not found once")
        new = ("        // insert chart" + NL + "        c = &chart;" + NL
               + "        for (ChartRect* ch : child)" + NL
               + "            if (ch)" + NL
               + "                ch->refreshFree();" + NL
               + "        refreshFree();" + NL
               + "        return this;" + NL)
        t = t.replace(old, new, 1)

        old = ("        root->RD.x = _textureSide - 1;" + NL + "        root->RD.y = _textureSide - 1;" + NL)
        if t.count(old) != 1:
            sys.exit("atlas root extent not found once")
        t = t.replace(old, old + "        root->refreshFree();  // cheshire: seed the bound" + NL, 1)

        # packCharts: seven million single-element vectors, and an unreserved array that
        # reallocates its way to 7 M elements. See the comments the replacement carries.
        old = ("    // list mesh edges (with duplicates)" + NL
               + "    std::vector<Edge> alledges;" + NL
               + "    for (int i = 0; i < _mesh.tris.size(); ++i)" + NL
               + "    {" + NL
               + "        int a = _mesh.tris[i].v[0];" + NL
               + "        int b = _mesh.tris[i].v[1];" + NL
               + "        int c = _mesh.tris[i].v[2];" + NL
               + "        Edge e1;" + NL
               + "        e1.pointIDs = std::make_pair(std::min(a, b), std::max(a, b));" + NL
               + "        e1.triangleIDs.emplace_back(i);" + NL
               + "        alledges.emplace_back(e1);" + NL
               + "        Edge e2;" + NL
               + "        e2.pointIDs = std::make_pair(std::min(b, c), std::max(b, c));" + NL
               + "        e2.triangleIDs.emplace_back(i);" + NL
               + "        alledges.emplace_back(e2);" + NL
               + "        Edge e3;" + NL
               + "        e3.pointIDs = std::make_pair(std::min(c, a), std::max(c, a));" + NL
               + "        e3.triangleIDs.emplace_back(i);" + NL
               + "        alledges.emplace_back(e3);" + NL
               + "    }" + NL
               + "    std::sort(alledges.begin(), alledges.end());" + NL)
        if t.count(old) != 1:
            sys.exit("packCharts edge list not found once")
        new = ("    // cheshire: one contiguous array of 12-byte PODs rather than 7,029,609 Edge objects each" + NL
               + "    // holding a std::vector<int> with a single element. Same keys, same initial order, so" + NL
               + "    // std::sort makes the same comparisons and produces the same permutation - which matters" + NL
               + "    // because the merge below only compares adjacent entries, so on a non-manifold edge the" + NL
               + "    // tie order decides which pairs are emitted." + NL
               + "    struct RawEdge" + NL
               + "    {" + NL
               + "        int p0, p1, tri;" + NL
               + "    };" + NL
               + "    std::vector<RawEdge> alledges;" + NL
               + "    alledges.reserve(static_cast<std::size_t>(_mesh.tris.size()) * 3);" + NL
               + "    for (int i = 0; i < _mesh.tris.size(); ++i)" + NL
               + "    {" + NL
               + "        int a = _mesh.tris[i].v[0];" + NL
               + "        int b = _mesh.tris[i].v[1];" + NL
               + "        int c = _mesh.tris[i].v[2];" + NL
               + "        alledges.push_back({std::min(a, b), std::max(a, b), i});" + NL
               + "        alledges.push_back({std::min(b, c), std::max(b, c), i});" + NL
               + "        alledges.push_back({std::min(c, a), std::max(c, a), i});" + NL
               + "    }" + NL
               + "    // the same lexicographic order std::pair<int,int> gave" + NL
               + "    std::sort(alledges.begin(), alledges.end(), [](const RawEdge& x, const RawEdge& y) {" + NL
               + "        return x.p0 != y.p0 ? x.p0 < y.p0 : x.p1 < y.p1;" + NL
               + "    });" + NL)
        t = t.replace(old, new, 1)

        old = ("    // merge edges (no duplicate)" + NL
               + "    std::vector<Edge> edges;" + NL
               + "    auto eit = alledges.begin() + 1;" + NL
               + "    while (eit != alledges.end())" + NL
               + "    {" + NL
               + "        auto& a = *(eit - 1);" + NL
               + "        auto& b = *eit;" + NL
               + "        if (a == b)" + NL
               + "        {" + NL
               + "            a.triangleIDs.insert(a.triangleIDs.end(), b.triangleIDs.begin(), b.triangleIDs.end());" + NL
               + "            sort(a.triangleIDs.begin(), a.triangleIDs.end());" + NL
               + "            edges.push_back(a);" + NL
               + "        }" + NL
               + "        ++eit;" + NL
               + "    }" + NL
               + "    alledges.clear();" + NL)
        if t.count(old) != 1:
            sys.exit("packCharts merge not found once")
        new = ("    // merge edges (no duplicate)" + NL
               + "    // cheshire: upstream appended b's single id to a's list, sorted the two, and pushed a." + NL
               + "    // Each entry is the left of a pair exactly once and the right exactly once, and is read" + NL
               + "    // before it is written, so every emitted edge held exactly two ids in ascending order -" + NL
               + "    // the size() != 2 test below never fired. Store the pair directly." + NL
               + "    std::vector<std::pair<int, int>> edges;" + NL
               + "    for (std::size_t i = 1; i < alledges.size(); ++i)" + NL
               + "    {" + NL
               + "        const RawEdge& a = alledges[i - 1];" + NL
               + "        const RawEdge& b = alledges[i];" + NL
               + "        if (a.p0 == b.p0 && a.p1 == b.p1)" + NL
               + "            edges.emplace_back(std::min(a.tri, b.tri), std::max(a.tri, b.tri));" + NL
               + "    }" + NL
               + "    alledges.clear();" + NL
               + "    alledges.shrink_to_fit();" + NL)
        t = t.replace(old, new, 1)

        old = ("    for (auto& e : edges)" + NL
               + "    {" + NL
               + "        if (e.triangleIDs.size() != 2)" + NL
               + "            continue;" + NL
               + "        int chartIDA = findChart(e.triangleIDs[0]);" + NL
               + "        int chartIDB = findChart(e.triangleIDs[1]);" + NL)
        if t.count(old) != 1:
            sys.exit("packCharts chart merge not found once")
        new = ("    for (auto& e : edges)" + NL
               + "    {" + NL
               + "        int chartIDA = findChart(e.first);" + NL
               + "        int chartIDB = findChart(e.second);" + NL)
        t = t.replace(old, new, 1)

        old = "        auto cameras = trisCams[i];" + NL
        if t.count(old) != 1:
            sys.exit("createCharts camera list not found once")
        t = t.replace(old, "        // cheshire: a reference, not a copy of the camera list per triangle" + NL
               + "        const auto& cameras = trisCams[i];" + NL, 1)

        uc.write_text(t, encoding="utf-8", newline=NL)

    # 5a. The 7-point fundamental solver's nullspace. docs/15 left kernel.fit as the largest phase
    #     of FeatureMatching - 1589.4 thread-seconds, 39 % of the stage, 111.7 M calls - and it is
    #     Nullspace2 running Eigen's JacobiSVD with ComputeFullV on a 9x9.
    #
    #     The 9x9 has two zero rows. encodeEpipolarEquation writes one row per correspondence and
    #     the minimal case has seven, so this is a full iterative 9x9 SVD for a 7x9 problem whose
    #     nullspace is exactly two-dimensional. Householder-QR the 9x7 transpose instead: the last
    #     two columns of Q are orthonormal and orthogonal to every row of A, so they are a basis of
    #     that nullspace, from one non-iterative factorisation.
    #
    #     This is the first change here that is NOT bit-identical to upstream, and it cannot be: a
    #     different factorisation gives a different BASIS for the same nullspace. What it does not
    #     change is the answer. The solver then solves det(F1 + a*F2) = 0 over the pencil, and the
    #     pencil is a property of the subspace, not of the basis chosen for it, so the fundamental
    #     matrices agree to rounding.
    #
    #     Measured against upstream over 50,000 synthetic systems, using upstream's own cubic
    #     coefficients and root solver (scratch harness, docs/17):
    #       general position     nullspace 7.6x, whole fit 6.75x; worst model difference 3.96e-09
    #                            against a control of 3.97e-09 - the control being JacobiSVD on the
    #                            7x9 block versus the 9x9, the same algorithm on mathematically
    #                            identical input. QR is as close to upstream as upstream is to a
    #                            trivial reformulation of itself.
    #       near-degenerate      whole fit 6.66x. 275 root-count flips, of which 274 are the SAME
    #                            systems for QR and the control, one unique each; two systems give
    #                            NaN in upstream too. On the 49,722 stable systems the worst
    #                            difference is 1.183e-04 for QR against 1.176e-04 for the control.
    #                            The instability is the ill-conditioned system's, not the method's.
    #
    #     Ten reconstructions per leg settled the quality question, and reversed what three runs
    #     had suggested: QR loses 165 landmarks (p=0.0008) and adds 0.0024 to RMSE (p=0.032), both
    #     real, both about 0.12 %. A trade, not a free win - so upstream's JacobiSVD stays the
    #     DEFAULT and the QR path is opt-in with CHESHIRE_QR_NULLSPACE=1. The flag is read through
    #     a function-local static: solve() runs 111.7 M times and a getenv per call would cost more
    #     than the change saves.
    alg = AV / "src/aliceVision/numeric/algebra.hpp"
    t = alg.read_text(encoding="utf-8")
    if "Nullspace2RankDeficient" not in t:
        nl_alg = "\r\n" if "\r\n" in t else "\n"
        old = "#include <Eigen/Core>" + nl_alg + "#include <Eigen/SVD>" + nl_alg
        if t.count(old) != 1:
            sys.exit("Eigen includes not found once in algebra.hpp")
        t = t.replace(old, old + "#include <Eigen/QR>  // cheshire" + nl_alg, 1)

        anchor = "template<typename TMat, typename TVec1, typename TVec2>" + nl_alg + "inline double Nullspace2("
        if t.count(anchor) != 1:
            sys.exit("Nullspace2 template not found once in algebra.hpp")
        helper = (
            "/// cheshire: basis of the two-dimensional nullspace of a system that is exactly rank" + nl_alg
            + "/// deficient by two - the minimal 7-point case, seven independent rows in nine columns." + nl_alg
            + "/// Householder-QR the transpose: the last two columns of Q are orthonormal and" + nl_alg
            + "/// orthogonal to every row of A. Not for overdetermined systems, where the SVD's answer" + nl_alg
            + "/// is a least-squares fit that this does not reproduce." + nl_alg
            + "template<typename TMatA, typename TVec1, typename TVec2>" + nl_alg
            + "inline void Nullspace2RankDeficient(const TMatA& A, TVec1& x1, TVec2& x2)" + nl_alg
            + "{" + nl_alg
            + "    Eigen::Matrix<double, 9, 7> At = A.template topRows<7>().transpose();" + nl_alg
            + "    Eigen::HouseholderQR<Eigen::Matrix<double, 9, 7>> qr(At);" + nl_alg
            + "    const Eigen::Matrix<double, 9, 9> Q = qr.householderQ();" + nl_alg
            + "    x1 = Q.col(8);" + nl_alg
            + "    x2 = Q.col(7);" + nl_alg
            + "}" + nl_alg + nl_alg)
        t = t.replace(anchor, helper + anchor, 1)
        alg.write_text(t, encoding="utf-8", newline="")

    f7 = AV / "src/aliceVision/multiview/relativePose/Fundamental7PSolver.cpp"
    t = f7.read_text(encoding="utf-8")
    if "cheshireQrNullspace" not in t:
        nl_f7 = "\r\n" if "\r\n" in t else "\n"
        # The same two lines appear in the over-determined branch, where Nullspace2 is doing a
        # LEAST-SQUARES fit that a QR nullspace does not reproduce, and again in the spherical
        # solver. Anchor on the minimal branch's own preamble so only that one is touched.
        old = ("        Mat9 A = Mat::Zero(9, 9);" + nl_f7
               + "        encodeEpipolarEquation(x1, x2, &A);" + nl_f7)
        if t.count(old) != 1:
            sys.exit("minimal-branch preamble not found once in Fundamental7PSolver.cpp")
        tail = ("        // find the two F matrices in the nullspace of A." + nl_f7
                + "        Nullspace2(A, f1, f2);" + nl_f7)
        head_end = t.index(old) + len(old)
        rest = t[head_end:]
        if rest.count(tail) < 1:
            sys.exit("minimal-branch Nullspace2 call not found after the preamble")
        old = tail
        new = ("        // cheshire: A is 9x9 with two zero rows, so this is a 7x9 system whose nullspace is" + nl_f7
               + "        // exactly two-dimensional - a Householder QR of the transpose gives a basis for it" + nl_f7
               + "        // without an iterative SVD. A different basis of the same nullspace spans the same" + nl_f7
               + "        // pencil, so det(F1 + a*F2) = 0 has the same solutions to rounding." + nl_f7
               + "        static const bool cheshireQrNullspace = ::cheshire::env::flag(\"CHESHIRE_QR_NULLSPACE\");" + nl_f7
               + "        static const bool cheshireQrAnnounced = []() {  // once per process, both paths (docs/04 marker rule)" + nl_f7
               + "            std::fprintf(stderr, cheshireQrNullspace ? \"[cheshire] 7-point nullspace: Householder QR (CHESHIRE_QR_NULLSPACE=1)\\n\"" + nl_f7
               + "                                                     : \"[cheshire] 7-point nullspace: SVD (default; CHESHIRE_QR_NULLSPACE=1 for QR)\\n\");" + nl_f7
               + "            return true; }();" + nl_f7
               + "        (void)cheshireQrAnnounced;" + nl_f7
               + "        if (cheshireQrNullspace)" + nl_f7
               + "            Nullspace2RankDeficient(A, f1, f2);" + nl_f7
               + "        else" + nl_f7
               + "            Nullspace2(A, f1, f2);" + nl_f7)
        t = t[:head_end] + rest.replace(old, new, 1)

        inc = "#include <aliceVision/numeric/polynomial.hpp>" + nl_f7
        if t.count(inc) != 1:
            sys.exit("polynomial.hpp include not found once in Fundamental7PSolver.cpp")
        t = t.replace(inc, inc + "#include <cstdlib>  // cheshire: CHESHIRE_QR_NULLSPACE" + nl_f7 + "#include <cstdio>   // cheshire: the announce line" + nl_f7, 1)
        f7.write_text(t, encoding="utf-8", newline="")

    # 5c. A stable order for GPU SIFT keypoints. PopSIFT returns the same keypoint set run to run
    #     (sorted diff 0 lines on 24,500 keypoints) in a different order each time, because octaves
    #     and orientations finish on the GPU in whatever order they finish. Downstream, order is
    #     not neutral: matching and the RANSAC seeds in SfM see it, so two runs on the same
    #     photographs pick different initial pairs and no pipeline is reproducible (docs/04, the
    #     skull turntable). Sorting by (x, y, scale, orientation), descriptor bytes as the tie-break,
    #     makes the .feat files a function of the image alone. CHESHIRE_SIFT_SORT=0 keeps the
    #     arrival order.
    ps = AV / "src/aliceVision/feature/sift/ImageDescriber_SIFT_popSIFT.cpp"
    t = ps.read_text(encoding="utf-8")
    if "cheshireSiftSort" not in t:
        inc = "#include <atomic>" + NL
        if t.count(inc) != 1:
            sys.exit("<atomic> include not found once in ImageDescriber_SIFT_popSIFT.cpp")
        t = t.replace(inc, inc + "#include <algorithm>  // cheshire: stable keypoint order" + NL
                      + "#include <cstdlib>" + NL + "#include <cstring>" + NL + "#include <numeric>" + NL, 1)
        tail = '    ALICEVISION_LOG_TRACE("aliceVision PopSIFT feature count : " << regionsCasted->RegionCount() << std::endl);' + NL
        if t.count(tail) != 1:
            sys.exit("PopSIFT feature-count trace not found once")
        sort_block = """    // cheshire: the keypoints arrive in GPU completion order, which differs run to run; put them
    // in an order that depends only on the image (see scripts/apply_hip_patch.py, step 5c)
    {
        static const bool cheshireSiftSort = []() {
            const bool on = ::cheshire::env::flag("CHESHIRE_SIFT_SORT", true);
            // if/else, not a ternary: ALICEVISION_LOG_INFO(a) expands to `stream << a` without
            // parentheses, so `stream << on ? A : B` logs the bool and discards both strings.
            if (on)
                ALICEVISION_LOG_INFO("cheshire: GPU SIFT keypoints in stable order (CHESHIRE_SIFT_SORT=0 for arrival order)");
            else
                ALICEVISION_LOG_INFO("cheshire: GPU SIFT keypoints in arrival order (CHESHIRE_SIFT_SORT=0)");
            return on;
        }();
        if (cheshireSiftSort)
        {
            auto& feats = regionsCasted->Features();
            auto& descs = regionsCasted->Descriptors();
            std::vector<std::size_t> order(feats.size());
            std::iota(order.begin(), order.end(), std::size_t(0));
            std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                const auto& fa = feats[a];
                const auto& fb = feats[b];
                if (fa.x() != fb.x()) return fa.x() < fb.x();
                if (fa.y() != fb.y()) return fa.y() < fb.y();
                if (fa.scale() != fb.scale()) return fa.scale() < fb.scale();
                if (fa.orientation() != fb.orientation()) return fa.orientation() < fb.orientation();
                return std::memcmp(descs[a].getData(), descs[b].getData(), 128) < 0;
            });
            std::vector<PointFeature> sortedFeats;
            std::vector<Descriptor<unsigned char, 128>> sortedDescs;
            sortedFeats.reserve(feats.size());
            sortedDescs.reserve(descs.size());
            for (std::size_t i : order)
            {
                sortedFeats.push_back(feats[i]);
                sortedDescs.push_back(descs[i]);
            }
            feats.swap(sortedFeats);
            descs.swap(sortedDescs);
        }
    }

"""
        t = t.replace(tail, sort_block.replace("\n", NL) + tail, 1)
        ps.write_text(t, encoding="utf-8", newline="")

    # 5d. Edge padding on the GPU. writeTexture's "dilate gutter" is two sequential sweeps over the
    #     whole atlas (67 M texels at 8192^2), run on the host after the port had already handed the
    #     atlas back; texturingGPU.cu now runs the same sweeps as wavefronts on the device before the
    #     download (the block above passes the padding to finish()), so writeTexture skips its own.
    #     The CPU fallback loop never sets the flag and pads as before.
    tx = AV / "src/aliceVision/mesh/Texturing.cpp"
    t = tx.read_text(encoding="utf-8")
    old_guard = "    if (!texParams.fillHoles && texParams.padding > 0 && level < 0)" + NL + "    {" + NL + "        const unsigned int padding = texParams.padding * 3;" + NL
    if "cheshireAtlasPadded)" not in t:
        if t.count(old_guard) != 1:
            sys.exit("writeTexture padding guard not found once")
        t = t.replace(old_guard,
                      "    if (cheshireAtlasPadded && !texParams.fillHoles && texParams.padding > 0 && level < 0)" + NL
                      + "        ALICEVISION_LOG_INFO(\"  - Edge padding (\" << texParams.padding * 3 << \" pixels) done on the GPU.\");" + NL
                      + "    if (!cheshireAtlasPadded && !texParams.fillHoles && texParams.padding > 0 && level < 0)" + NL
                      + "    {" + NL + "        const unsigned int padding = texParams.padding * 3;" + NL, 1)
        tx.write_text(t, encoding="utf-8", newline="")

    # 5e. The textured mesh straight to OBJ + MTL. saveAs builds an Assimp scene - every (vertex, uv)
    #     pair deduplicated through a std::map, positions and uvs copied into aiMesh arrays - and
    #     exports through Assimp's OBJ writer, 14 s for the engine bay's 1.2 M triangles. The same
    #     content written directly: every mesh vertex as `v` (y and z negated as upstream does), every
    #     uv as `vt u v 0`, then per atlas `usemtl material_<udim>` and `f v/vt v/vt v/vt`, 1-based,
    #     9 significant digits of the FLOAT value (the mesh holds doubles; Assimp's aiVector3D is float,
    #     so upstream's files carry float precision and the direct writer prints the same numbers); the
    #     MTL carries the same Kd/Ka/Ks/illum/map_Kd lines. OBJ only, and
    #     only when the material has no normal, bump or displacement maps (those keep Assimp).
    #     CHESHIRE_OBJ_ASSIMP=1 keeps upstream; CHESHIRE_OBJ_CHECK=1 also writes Assimp's file next to
    #     it as <basename>.assimp.obj for scripts/check_textured_obj.py.
    t = tx.read_text(encoding="utf-8")
    if "cheshireAssimpPath" not in t:
        head = '    ALICEVISION_LOG_INFO("Saving " << meshFileTypeStr << " mesh file using Assimp.");' + NL
        if t.count(head) != 1:
            sys.exit("saveAs Assimp log line not found once")
        block = r"""    // cheshire: OBJ and MTL straight to the files (scripts/apply_hip_patch.py, step 5e)
    std::string cheshireAssimpPath = filepath;
    if (meshFileType == EFileType::OBJ && !::cheshire::env::flag("CHESHIRE_OBJ_ASSIMP") && !_atlases.empty()
        && material.getTextures(Material::TextureType::NORMAL).empty()
        && material.getTextures(Material::TextureType::BUMP).empty()
        && material.getTextures(Material::TextureType::DISPLACEMENT).empty())
    {
        const std::string mtlName = basename + ".mtl";
        const StaticVector<std::string>& diffuse = material.getTextures(Material::TextureType::DIFFUSE);
        ALICEVISION_LOG_INFO("Saving obj mesh file (cheshire direct writer): " << mesh->pts.size() << " vertices, " << mesh->uvCoords.size()
                                                                              << " uvs, " << mesh->tris.size() << " faces, " << _atlases.size() << " materials.");
        FILE* f = std::fopen(filepath.c_str(), "wb");
        if (f == nullptr)
            throw std::runtime_error("Cannot open mesh file for writing: " + filepath);
        std::vector<char> buf(1 << 22);
        std::size_t used = 0;
        auto flush = [&]() { if (used) { std::fwrite(buf.data(), 1, used, f); used = 0; } };
        auto put = [&](const char* fmt, auto... args) {
            if (used + 256 > buf.size()) flush();
            used += std::snprintf(buf.data() + used, buf.size() - used, fmt, args...);
        };
        put("# textured mesh, written by Cheshire (AliceVision)\n\nmtllib %s\n\n", mtlName.c_str());
        for (int i = 0; i < mesh->pts.size(); ++i)
            put("v %.9g %.9g %.9g\n", double(float(mesh->pts[i].x)), double(float(-mesh->pts[i].y)), double(float(-mesh->pts[i].z)));
        put("\n");
        for (int i = 0; i < mesh->uvCoords.size(); ++i)
            put("vt %.9g %.9g 0\n", double(float(mesh->uvCoords[i].x)), double(float(mesh->uvCoords[i].y)));
        for (int atlasId = 0; atlasId < _atlases.size(); ++atlasId)
        {
            put("\nusemtl material_%s\n", Material::textureId(atlasId).c_str());
            for (const int triangleId : _atlases[atlasId])
            {
                const auto& tri = mesh->tris[triangleId];
                const auto& uv = mesh->trisUvIds[triangleId];
                put("f %d/%d %d/%d %d/%d\n", tri.v[0] + 1, uv.m[0] + 1, tri.v[1] + 1, uv.m[1] + 1, tri.v[2] + 1, uv.m[2] + 1);
            }
        }
        flush();
        std::fclose(f);
        const std::string mtlPath = (dir / mtlName).string();
        FILE* m = std::fopen(mtlPath.c_str(), "wb");
        if (m == nullptr)
            throw std::runtime_error("Cannot open material file for writing: " + mtlPath);
        std::fprintf(m, "# textured mesh materials, written by Cheshire (AliceVision)\n\n");
        for (int atlasId = 0; atlasId < _atlases.size(); ++atlasId)
        {
            std::fprintf(m, "newmtl material_%s\n", Material::textureId(atlasId).c_str());
            std::fprintf(m, "Kd %.9g %.9g %.9g\n", double(material.diffuse.r), double(material.diffuse.g), double(material.diffuse.b));
            std::fprintf(m, "Ka %.9g %.9g %.9g\n", double(material.ambient.r), double(material.ambient.g), double(material.ambient.b));
            std::fprintf(m, "Ks %.9g %.9g %.9g\n", double(material.specular.r), double(material.specular.g), double(material.specular.b));
            std::fprintf(m, "illum 1\n");
            if (diffuse.size() == _atlases.size())
                std::fprintf(m, "map_Kd %s\n", diffuse[atlasId].c_str());
            std::fprintf(m, "\n");
        }
        std::fclose(m);
        if (!::cheshire::env::flag("CHESHIRE_OBJ_CHECK"))
        {
            ALICEVISION_LOG_INFO("Mesh saved.");
            return;
        }
        cheshireAssimpPath = (dir / (basename + ".assimp." + meshFileTypeStr)).string();
        ALICEVISION_LOG_INFO("CHESHIRE_OBJ_CHECK: also writing Assimp's file to " << cheshireAssimpPath);
    }
"""
        t = t.replace(head, block.replace("\n", NL) + head, 1)
        old_export = "exporter.Export(&scene, pFormatId, filepath, pPreprocessing)"
        if t.count(old_export) != 1:
            sys.exit("Assimp Export call not found once")
        t = t.replace(old_export, "exporter.Export(&scene, pFormatId, cheshireAssimpPath, pPreprocessing)", 1)
        inc = "#include <cstdlib>  // cheshire" + NL
        if t.count(inc) != 1:
            sys.exit("cheshire cstdlib include not found once in Texturing.cpp")
        t = t.replace(inc, inc + "#include <cstdio>   // cheshire: direct OBJ writer" + NL + "#include <stdexcept>" + NL, 1)
        tx.write_text(t, encoding="utf-8", newline="")

    # 5f. CUDA camera mipmaps counted by the bridge. cudaMallocMipmappedArray is driver memory that
    #     never passes through cudaMalloc, so on CUDA the bridge saw no "image" bytes at all: no image
    #     line in the summary, and on a small card a budget the planner could commit but the card
    #     could not hold (bridge.h, the clamp comment). The array is noted with its estimated bytes
    #     (every level, the texel type the build uses) right after creation and forgotten before it
    #     is freed. Same on HIP when the platform's native mipmapped arrays are used
    #     (CHESHIRE_NATIVE_MIPMAP); the emulation counts its own levels in mipmap_emu.h, and forget
    #     of an unknown key is a no-op.
    dm = AV / "src/aliceVision/depthMap/cuda/imageProcessing/deviceMipmappedArray.cu"
    t = dm.read_text(encoding="utf-8")
    if "noteExternal" not in t:
        old = "    CHECK_CUDA_RETURN_ERROR(cudaMallocMipmappedArray(out_mipmappedArrayPtr, &desc, imgSize, levels));" + NL
        if t.count(old) != 1:
            sys.exit("cudaMallocMipmappedArray call not found once in deviceMipmappedArray.cu")
        t = t.replace(old, old + """#if !defined(CHESHIRE_EMULATE_MIPMAP)
    {
        // cheshire: count the array's VRAM in the bridge (scripts/apply_hip_patch.py, step 5f).
        // CUDA, and HIP with the platform's own mipmapped arrays: driver memory the bridge cannot
        // own. The HIP emulation (CHESHIRE_EMULATE_MIPMAP, cuda_to_hip.h) counts its own levels.
        size_t bytes = 0, w = in_imgSize.x(), h = in_imgSize.y();
        for (unsigned l = 0; l < levels; ++l)
        {
            bytes += w * h * sizeof(CudaRGBA);  // the stored texel: 8 bytes as half4 under USE_HALF (memory.hpp)
            w = w > 1 ? w / 2 : 1;
            h = h > 1 ? h / 2 : 1;
        }
        cheshire::bridge::noteExternal(*out_mipmappedArrayPtr, bytes, cheshire::bridge::Class::Image);
    }
#endif
""".replace("\n", NL), 1)
        dm.write_text(t, encoding="utf-8", newline="")
    # 5f (fix, 2026-09-24): an already-patched tree counted native mipmaps at half their size;
    # CudaRGBA is the stored texel, 8 bytes as half4 under ALICEVISION_DEPTHMAP_TEXTURE_USE_HALF.
    t = dm.read_text(encoding="utf-8")
    old = ("            bytes += w * h * sizeof(CudaRGBA)" + NL + "#ifdef ALICEVISION_DEPTHMAP_TEXTURE_USE_HALF" + NL
           + "                     / 2" + NL + "#endif" + NL + "                ;" + NL)
    if old in t:
        t = t.replace(old, "            bytes += w * h * sizeof(CudaRGBA);  // the stored texel: 8 bytes as half4 under USE_HALF (memory.hpp)" + NL, 1)
        dm.write_text(t, encoding="utf-8", newline="")
    di = AV / "src/aliceVision/depthMap/cuda/host/DeviceMipmapImage.cpp"
    t = di.read_text(encoding="utf-8")
    if "forgetExternal" not in t:
        for old in ("        CHECK_CUDA_RETURN_ERROR_NOEXCEPT(cudaFreeMipmappedArray(_mipmappedArray));" + NL,
                    "        CHECK_CUDA_RETURN_ERROR(cudaFreeMipmappedArray(_mipmappedArray));" + NL):
            if t.count(old) != 1:
                sys.exit("cudaFreeMipmappedArray call not found once in DeviceMipmapImage.cpp")
            # braced: upstream's `if (_mipmappedArray != nullptr)` has no braces, so an inserted
            # statement would become the if-body and the free would run unconditionally (it did:
            # "invalid argument" from freeing a null handle, first build of this step).
            t = t.replace(old, "        {" + NL + "            cheshire::bridge::forgetExternal(_mipmappedArray);  // cheshire, step 5f" + NL
                          + "    " + old + "        }" + NL, 1)
        inc = "#include <aliceVision/depthMap/cuda/imageProcessing/deviceMipmappedArray.hpp>" + NL
        if t.count(inc) != 1:
            sys.exit("deviceMipmappedArray.hpp include not found once in DeviceMipmapImage.cpp")
        t = t.replace(inc, inc + "#include <aliceVision/depthMap/cuda/host/memory.hpp>  // cheshire: the bridge" + NL, 1)
        di.write_text(t, encoding="utf-8", newline="")

    # 5g. PrepareDenseScene phase profile. The node is read (JPEG decode), exposure + mask,
    #     undistort (per-pixel bilinear through the camera model) and an EXR write per view; which of
    #     the four costs what is not visible in any log. CHESHIRE_PDS_PROFILE=1 sums each phase over
    #     the threads and prints the four totals when the node finishes. Same bytes out.
    pds = AV / "src/software/pipeline/main_prepareDenseScene.cpp"
    t = pds.read_text(encoding="utf-8")
    if "cheshirePdsProfile" not in t:
        inc = "#include <aliceVision/camera/cameraUndistortImage.hpp>" + NL
        if t.count(inc) != 1:
            sys.exit("cameraUndistortImage include not found once in main_prepareDenseScene.cpp")
        t = t.replace(inc, inc + r"""#include <atomic>   // cheshire: CHESHIRE_PDS_PROFILE
#include <chrono>
#include <cstdio>
#include <cstdlib>
namespace {
// cheshire: per-phase seconds summed over threads (scripts/apply_hip_patch.py, step 5g)
struct CheshirePdsProfile
{
    bool on = ::cheshire::env::flag("CHESHIRE_PDS_PROFILE");
    std::atomic<long long> readUs{0}, prepUs{0}, undistortUs{0}, writeUs{0}, views{0};
    ~CheshirePdsProfile()
    {
        if (on)
            std::fprintf(stderr, "[cheshire] prepareDenseScene profile: %lld views; thread-seconds: read %.1f, exposure+mask %.1f, undistort %.1f, write %.1f\n",
                         views.load(), readUs.load() / 1e6, prepUs.load() / 1e6, undistortUs.load() / 1e6, writeUs.load() / 1e6);
    }
} cheshirePdsProfile;
inline long long cheshireUsSince(std::chrono::steady_clock::time_point t)
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t).count();
}
}  // namespace
""".replace("\n", NL), 1)
        old_read = "    ImageT image, image_ud;" + NL + "    readImage(srcImage, image, image::EImageColorSpace::LINEAR);" + NL
        if t.count(old_read) != 1:
            sys.exit("process() readImage not found once")
        t = t.replace(old_read,
                      "    ImageT image, image_ud;" + NL
                      + "    auto cheshireT = std::chrono::steady_clock::now();  // cheshire, step 5g" + NL
                      + "    readImage(srcImage, image, image::EImageColorSpace::LINEAR);" + NL
                      + "    cheshirePdsProfile.readUs += cheshireUsSince(cheshireT); cheshireT = std::chrono::steady_clock::now();" + NL, 1)
        old_mask = "    // mask" + NL + "    maskFunc(image);" + NL
        if t.count(old_mask) != 1:
            sys.exit("process() maskFunc not found once")
        t = t.replace(old_mask, old_mask + "    cheshirePdsProfile.prepUs += cheshireUsSince(cheshireT); cheshireT = std::chrono::steady_clock::now();" + NL, 1)
        old_ud = "        UndistortImage(image, cam, image_ud, pixZero);" + NL + "        writeImage(dstColorImage, image_ud, image::ImageWriteOptions(), metadata);" + NL
        if t.count(old_ud) != 1:
            sys.exit("process() undistort+write not found once")
        t = t.replace(old_ud,
                      "        UndistortImage(image, cam, image_ud, pixZero);" + NL
                      + "        cheshirePdsProfile.undistortUs += cheshireUsSince(cheshireT); cheshireT = std::chrono::steady_clock::now();" + NL
                      + "        writeImage(dstColorImage, image_ud, image::ImageWriteOptions(), metadata);" + NL
                      + "        cheshirePdsProfile.writeUs += cheshireUsSince(cheshireT); ++cheshirePdsProfile.views;" + NL, 1)
        old_w2 = "    else" + NL + "    {" + NL + "        writeImage(dstColorImage, image, image::ImageWriteOptions(), metadata);" + NL + "    }" + NL
        if t.count(old_w2) != 1:
            sys.exit("process() plain write not found once")
        t = t.replace(old_w2,
                      "    else" + NL + "    {" + NL
                      + "        writeImage(dstColorImage, image, image::ImageWriteOptions(), metadata);" + NL
                      + "        cheshirePdsProfile.writeUs += cheshireUsSince(cheshireT); ++cheshirePdsProfile.views;" + NL + "    }" + NL, 1)
        pds.write_text(t, encoding="utf-8", newline="")

    # 5h. Undistortion coordinate map, once per intrinsic. UndistortImage evaluates the camera model
    #     (ima2cam, the distortion polynomial, cam2ima) for every output pixel of every view; on the
    #     engine bay that is 153 of PrepareDenseScene's 367 thread-seconds, for 107 views that share
    #     ONE intrinsic. The distorted coordinate depends only on the intrinsic, the output size and
    #     the principal-point correction, so it is computed once per such key and kept; the per-view
    #     work is the bilinear sample alone. Same doubles, same contains() test, same sampler call:
    #     the same bytes out. CHESHIRE_UNDISTORT_MAP=0 disables; CHESHIRE_UNDISTORT_MAP_MB caps the
    #     cache (default 2048 MB; a 12 MP map is 195 MB); beyond the cap the original loop runs.
    cu = AV / "src/aliceVision/camera/cameraUndistortImage.hpp"
    t = cu.read_text(encoding="utf-8")
    if "cheshire_undistort" not in t:   # the namespace the helper defines; the guard must name something the patch emits
        inc = "#include <aliceVision/image/io.hpp>" + NL
        if t.count(inc) != 1:
            sys.exit("io.hpp include not found once in cameraUndistortImage.hpp")
        helper = r"""#include <cstdlib>   // cheshire: undistortion map cache (scripts/apply_hip_patch.py, step 5h)
#include <memory>
#include <mutex>
#include <vector>

namespace aliceVision {
namespace camera {
namespace cheshire_undistort {

struct MapKey
{
    std::vector<double> params;
    int type = 0, w = 0, h = 0, roiW = 0, roiH = 0, xOff = 0, yOff = 0;
    double ppx = 0, ppy = 0;
    bool operator==(const MapKey& o) const
    {
        return params == o.params && type == o.type && w == o.w && h == o.h && roiW == o.roiW && roiH == o.roiH
            && xOff == o.xOff && yOff == o.yOff && ppx == o.ppx && ppy == o.ppy;
    }
};
struct MapEntry
{
    MapKey key;
    std::shared_ptr<const std::vector<Vec2>> map;   // roiW x roiH distorted source coordinates
};
struct Cache
{
    std::mutex m;
    std::vector<MapEntry> entries;
    std::size_t bytes = 0;
    std::size_t capBytes = std::size_t(2048) << 20;
    bool enabled = true;
    bool announced = false;
    Cache()
    {
        enabled = ::cheshire::env::flag("CHESHIRE_UNDISTORT_MAP", true);
        capBytes = std::size_t(::cheshire::env::integer("CHESHIRE_UNDISTORT_MAP_MB", 2048)) << 20;
    }
};
inline Cache& cache() { static Cache c; return c; }

// The map for this key, computed on first use with exactly the expression UndistortImage used
// per pixel; nullptr when the cache is off or full (the caller then runs the original loop).
inline std::shared_ptr<const std::vector<Vec2>> mapFor(const IntrinsicBase* intrinsicPtr, int roiW, int roiH,
                                                       int xOff, int yOff, const Vec2& ppCorrection)
{
    Cache& c = cache();
    if (!c.enabled) return nullptr;
    MapKey key;
    key.params = intrinsicPtr->getParameters();
    key.type = int(intrinsicPtr->getType());
    key.w = int(intrinsicPtr->w()); key.h = int(intrinsicPtr->h());
    key.roiW = roiW; key.roiH = roiH; key.xOff = xOff; key.yOff = yOff;
    key.ppx = ppCorrection(0); key.ppy = ppCorrection(1);
    {
        std::lock_guard<std::mutex> g(c.m);
        for (const MapEntry& e : c.entries)
            if (e.key == key) return e.map;
    }
    const std::size_t need = std::size_t(roiW) * roiH * sizeof(Vec2);
    {
        std::lock_guard<std::mutex> g(c.m);
        if (c.bytes + need > c.capBytes)
        {
            if (!c.announced)
            {
                c.announced = true;
                ALICEVISION_LOG_INFO("cheshire: undistort map: " << roiW << "x" << roiH << " would exceed CHESHIRE_UNDISTORT_MAP_MB, computing per view");
            }
            return nullptr;
        }
    }
    auto m = std::make_shared<std::vector<Vec2>>(std::size_t(roiW) * roiH);
    Vec2* out = m->data();
#pragma omp parallel for
    for (int y = 0; y < roiH; ++y)
    {
        for (int x = 0; x < roiW; ++x)
        {
            const Vec2 undisto_pix(x + xOff, y + yOff);
            out[std::size_t(y) * roiW + x] = intrinsicPtr->getDistortedPixel(undisto_pix + ppCorrection);
        }
    }
    std::lock_guard<std::mutex> g(c.m);
    for (const MapEntry& e : c.entries)   // another thread may have filled the same key meanwhile
        if (e.key == key) return e.map;
    c.entries.push_back(MapEntry{key, m});
    c.bytes += need;
    ALICEVISION_LOG_INFO("cheshire: undistort map: " << roiW << "x" << roiH << " for one intrinsic, computed once ("
                         << (need >> 20) << " MB; " << c.entries.size() << " cached, CHESHIRE_UNDISTORT_MAP=0 to disable)");
    return m;
}

}  // namespace cheshire_undistort
}  // namespace camera
}  // namespace aliceVision
"""
        t = t.replace(inc, inc + helper.replace("\n", NL), 1)
        old_loop = ("#pragma omp parallel for" + NL
                    + "    for (int y = 0; y < heightRoi; ++y)" + NL
                    + "    {" + NL
                    + "        for (int x = 0; x < widthRoi; ++x)" + NL
                    + "        {" + NL
                    + "            const Vec2 undisto_pix(x + xOffset, y + yOffset);" + NL
                    + "            // compute coordinates with distortion" + NL
                    + "            const Vec2 disto_pix = intrinsicPtr->getDistortedPixel(undisto_pix + ppCorrection);" + NL)
        if t.count(old_loop) != 1:
            sys.exit("UndistortImage (intrinsicPtr overload) pixel loop not found once")
        new_loop = ("    // cheshire: the distorted coordinates come from the per-intrinsic map when there is one" + NL
                    + "    const auto cheshireMap = cheshire_undistort::mapFor(intrinsicPtr, widthRoi, heightRoi, xOffset, yOffset, ppCorrection);" + NL
                    + "    const Vec2* cheshireLut = cheshireMap ? cheshireMap->data() : nullptr;" + NL
                    + "#pragma omp parallel for" + NL
                    + "    for (int y = 0; y < heightRoi; ++y)" + NL
                    + "    {" + NL
                    + "        for (int x = 0; x < widthRoi; ++x)" + NL
                    + "        {" + NL
                    + "            const Vec2 undisto_pix(x + xOffset, y + yOffset);" + NL
                    + "            // compute coordinates with distortion" + NL
                    + "            const Vec2 disto_pix = cheshireLut ? cheshireLut[std::size_t(y) * widthRoi + x]" + NL
                    + "                                              : intrinsicPtr->getDistortedPixel(undisto_pix + ppCorrection);" + NL)
        t = t.replace(old_loop, new_loop, 1)
        cu.write_text(t, encoding="utf-8", newline="")

    # 5i. Bundle adjustment profile. SfM on the engine bay is 63 % bundle adjustment (docs/04), and
    #     nothing says whether a run is Jacobian evaluation (autodiff over every observation) or the
    #     Schur solve. Ceres measures both; CHESHIRE_BA_PROFILE=1 prints its numbers after each solve.
    bac = AV / "src/aliceVision/sfm/bundle/BundleAdjustmentCeres.cpp"
    t = bac.read_text(encoding="utf-8")
    if "CHESHIRE_BA_PROFILE" not in t:
        old = "    ceres::Solve(options, &problem, &summary);" + NL
        if t.count(old) != 1:
            sys.exit("ceres::Solve call not found once in BundleAdjustmentCeres.cpp")
        t = t.replace(old, old + r"""    // cheshire: Ceres' own time split, one line per solve (scripts/apply_hip_patch.py, step 5i)
    {
        static const bool cheshireBaProfile = ::cheshire::env::flag("CHESHIRE_BA_PROFILE");   // ::, not sfm::cheshire
        if (cheshireBaProfile)
            ALICEVISION_LOG_INFO("cheshire: BA profile: total " << summary.total_time_in_seconds << " s = residuals "
                                 << summary.residual_evaluation_time_in_seconds << " + jacobians " << summary.jacobian_evaluation_time_in_seconds
                                 << " + linear solver " << summary.linear_solver_time_in_seconds << " + other; "
                                 << summary.iterations.size() << " iterations, " << summary.num_threads_used << " threads, "
                                 << ceres::LinearSolverTypeToString(summary.linear_solver_type_used) << ", "
                                 << summary.num_residual_blocks << " residual blocks, " << summary.num_parameter_blocks << " parameter blocks");
        if (sfm::cheshire::evalProfile())
        {
            // step A1 (0.3.6): the arithmetic inside the analytic Evaluate against Ceres' phases, in thread-seconds
            const auto e = sfm::cheshire::evalTake();
            const int thr = std::max(1, summary.num_threads_used);
            ALICEVISION_LOG_INFO("cheshire: BA eval profile: inside Evaluate, jacobians " << e.jacNs * 1e-9 << " thread-s in " << e.jacCalls
                                 << " calls, residuals only " << e.resNs * 1e-9 << " thread-s in " << e.resCalls << " calls; Ceres' phases "
                                 << summary.jacobian_evaluation_time_in_seconds * thr << " and " << summary.residual_evaluation_time_in_seconds * thr
                                 << " thread-s (" << thr << " threads)");
        }
    }
""".replace("\n", NL), 1)
        if "#include <cstdlib>" not in t:
            inc0 = t.index("#include")
            t = t[:inc0] + "#include <cstdlib>  // cheshire: CHESHIRE_BA_PROFILE" + NL + t[inc0:]
        bac.write_text(t, encoding="utf-8", newline="")

    # 5j. The texture downscale on the device. After padding, writeTexture ran imageAlgo::resizeImage
    #     (OIIO resize, lanczos3 for downsizing) on the host: 4.1 s per 8192^2 atlas on the RX 9070 box,
    #     the largest piece of the node once padding moved. finish() now produces the downscaled atlas
    #     (texturingGPU.cu: OIIO's tap weights computed on the host exactly as OIIO computes them, the
    #     accumulation on the device in OIIO's order) and writeTexture uses it; CHESHIRE_GPU_RESIZE=0
    #     keeps the host path, CHESHIRE_GPU_RESIZE_CHECK=1 runs both and counts differing texels.
    tx = AV / "src/aliceVision/mesh/Texturing.cpp"
    t = tx.read_text(encoding="utf-8")
    if "GPU resize check" not in t:
        old = ('        ALICEVISION_LOG_INFO("  - Downscaling texture (" << texParams.downscale << "x).");' + NL
               + "        imageAlgo::resizeImage(texParams.downscale, atlasTexture.img, resizedColorBuffer);" + NL)
        if t.count(old) != 1:
            sys.exit("writeTexture downscale call not found once")
        new = r"""        if (cheshireResizedAtlas != nullptr)
        {
            // cheshire: the device produced it (scripts/apply_hip_patch.py, step 5j)
            ALICEVISION_LOG_INFO("  - Downscaling texture (" << texParams.downscale << "x) done on the GPU.");
            if (::cheshire::env::flag("CHESHIRE_GPU_RESIZE_CHECK"))
            {
                image::Image<image::RGBfColor> hostResized;
                imageAlgo::resizeImage(texParams.downscale, atlasTexture.img, hostResized);
                std::size_t bad = 0;
                const std::size_t n = std::size_t(hostResized.width()) * hostResized.height();
                const float* a = reinterpret_cast<const float*>(hostResized.data());
                const float* b = reinterpret_cast<const float*>(cheshireResizedAtlas->data());
                if (hostResized.width() != cheshireResizedAtlas->width() || hostResized.height() != cheshireResizedAtlas->height())
                    bad = n;
                else
                    for (std::size_t i = 0; i < n * 3; ++i)
                        if (a[i] != b[i]) { ++bad; }
                ALICEVISION_LOG_INFO("cheshire: GPU resize check: texel channels differing from OpenImageIO: " << bad << " of " << n * 3);
            }
            resizedColorBuffer = *cheshireResizedAtlas;
        }
        else
        {
            ALICEVISION_LOG_INFO("  - Downscaling texture (" << texParams.downscale << "x).");
            imageAlgo::resizeImage(texParams.downscale, atlasTexture.img, resizedColorBuffer);
        }
"""
        t = t.replace(old, new.replace("\n", NL), 1)
        tx.write_text(t, encoding="utf-8", newline="")

    # 5k. Incremental SfM: the resection pass that ends without its bundle adjustment. The main
    #     loop runs a BA every N resected views; when findNextBestViews finds no candidate above its
    #     score threshold the loop exits with the views resected since the last BA still pending -
    #     never bundle-adjusted, never handed to the local-BA graph - and the next pass records them
    #     as previously reconstructed. They keep their poses and observe landmarks, so a later new
    #     view's edge to one of them is _nodePerViewId.at() on a view the graph never saw: the
    #     "[fatal] invalid map<K, T> key" of Meshroom #2344, reproduced three times on the 884-view
    #     False Door at views 830-834 (docs/04). Two changes: the pass finishes with the BA it owed
    #     (CHESHIRE_SFM_PENDING_BA=0 restores upstream), and the graph skips an edge whose endpoint
    #     it does not hold instead of throwing. Both announce.
    eng = AV / "src/aliceVision/sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.cpp"
    t = eng.read_text(encoding="utf-8")
    if "CHESHIRE_SFM_PENDING_BA" not in t:
        old = "    std::size_t globalIteration = 0;" + NL
        if t.count(old) != 1:
            sys.exit("globalIteration declaration not found once in ReconstructionEngine_sequentialSfM.cpp")
        t = t.replace(old, old + r"""    // cheshire: see the block after the resection loop (scripts/apply_hip_patch.py, step 5k)
    static const bool cheshirePendingBA = ::cheshire::env::flag("CHESHIRE_SFM_PENDING_BA", true);   // ::, not sfm::cheshire
    if (cheshirePendingBA)
        ALICEVISION_LOG_INFO("cheshire: incremental SfM: a resection pass that ends without a bundle adjustment gets one before the next pass (CHESHIRE_SFM_PENDING_BA=0 restores upstream)");
    else
        ALICEVISION_LOG_INFO("cheshire: incremental SfM: pending bundle adjustment disabled by CHESHIRE_SFM_PENDING_BA=0 (upstream behaviour)");
""".replace("\n", NL), 1)
        old = ('        if (_params.rig.useRigConstraint && !_sfmData.getRigs().empty())' + NL + '        {' + NL
               + '            ALICEVISION_LOG_INFO("Rig(s) calibration start");')
        if t.count(old) != 1:
            sys.exit("rig calibration block not found once in ReconstructionEngine_sequentialSfM.cpp")
        t = t.replace(old, r"""        // cheshire: the views resected since the last bundle adjustment, when the loop above ended
        // without one (no candidate reached the score threshold). Upstream leaves them with their
        // resection pose, no refinement and no node in the local-BA graph, and the next pass counts
        // them as old; a later edge to one of them throws. Finish the pass as a full group would.
        // (scripts/apply_hip_patch.py, step 5k)
        if (cheshirePendingBA)
        {
            std::set<IndexT> pendingViews;
            const std::set<IndexT> reconstructedNow = _sfmData.getValidViews();
            std::set_difference(reconstructedNow.begin(), reconstructedNow.end(),
                                prevReconstructedViews.begin(), prevReconstructedViews.end(),
                                std::inserter(pendingViews, pendingViews.end()));
            if (!pendingViews.empty())
            {
                ALICEVISION_LOG_INFO("cheshire: " << pendingViews.size() << " views resected since the last bundle adjustment were still pending when the resection loop ended; triangulating and bundle-adjusting them");
                triangulate(prevReconstructedViews, pendingViews);
                bundleAdjustment(pendingViews);
                prevReconstructedViews = _sfmData.getValidViews();
                registerChanges(linkedViewIds, pendingViews);
                std::set_union(potentials.begin(), potentials.end(), linkedViewIds.begin(), linkedViewIds.end(),
                               std::inserter(potentials, potentials.end()));
                ++_resectionId;
            }
        }

""".replace("\n", NL) + old, 1)
        for h in ("<cstdlib>", "<iterator>", "<string>"):
            if ("#include " + h) not in t:
                inc0 = t.index("#include")
                t = t[:inc0] + "#include " + h + "  // cheshire: step 5k" + NL + t[inc0:]
        eng.write_text(t, encoding="utf-8", newline="")

    lbg = AV / "src/aliceVision/sfm/LocalBundleAdjustmentGraph.cpp"
    t = lbg.read_text(encoding="utf-8")
    if "cheshireSkippedEdges" not in t:
        old = ("        for (const Pair& edge : newEdges)" + NL
               + "            _graph.addEdge(_nodePerViewId.at(edge.first), _nodePerViewId.at(edge.second));" + NL)
        if t.count(old) != 1:
            sys.exit("edge loop not found once in LocalBundleAdjustmentGraph.cpp")
        t = t.replace(old, r"""        // cheshire: an edge to a posed view the graph was never handed is skipped, not thrown on
        // (scripts/apply_hip_patch.py, step 5k; the engine now hands every view over, this is the guard)
        std::size_t cheshireSkippedEdges = 0;
        for (const Pair& edge : newEdges)
        {
            const auto a = _nodePerViewId.find(edge.first);
            const auto b = _nodePerViewId.find(edge.second);
            if (a == _nodePerViewId.end() || b == _nodePerViewId.end())
            {
                ++cheshireSkippedEdges;
                continue;
            }
            _graph.addEdge(a->second, b->second);
        }
        if (cheshireSkippedEdges != 0)
            ALICEVISION_LOG_WARNING("cheshire: local BA graph: " << cheshireSkippedEdges << " edges to posed views the graph was never handed were skipped (upstream throws here)");
""".replace("\n", NL), 1)
        lbg.write_text(t, encoding="utf-8", newline="")

    # the switch in the --help text, which is what meshroom-pair gates a package on
    msf = AV / "src/software/pipeline/main_incrementalSfM.cpp"
    t = msf.read_text(encoding="utf-8")
    if "CHESHIRE_SFM_PENDING_BA" not in t:
        old = 'CmdLine cmdline("Sequential/Incremental reconstruction.' + chr(92) + 'n"'
        if t.count(old) != 1:
            sys.exit("incrementalSfM CmdLine description not found once")
        t = t.replace(old, 'CmdLine cmdline("Sequential/Incremental reconstruction (cheshire: a resection pass that ends without a bundle adjustment gets one; CHESHIRE_SFM_PENDING_BA=0 restores upstream).' + chr(92) + 'n"', 1)
        msf.write_text(t, encoding="utf-8", newline="")

    # 5l. No FMA contraction in the ports on the CUDA backend either. Every port file carries
    #     `#pragma clang fp contract(off)` so a*b+c rounds twice as the CPU reference does; nvcc
    #     ignores that pragma and contracts by default (--fmad=true), so the CUDA build of the same
    #     kernels rounded once. Found by the GTX 1080 Ti gate on the first float-exact self-check that
    #     ran there: GPU resize 7,772,469 of 50,331,648 channels differing from OpenImageIO, against
    #     0 on every HIP card. Upstream's own depth-map kernels are left alone: they were built with
    #     contraction on, and byte-identity with the CUDA reference depends on it.
    fmad_re = re.compile(r"^(\s*)list\(APPEND (\w+)_files_sources ((?:gpu/\S+\.cu\s?)+)\)\s*$", re.M)
    for cml in (AV / "src/aliceVision/matching/CMakeLists.txt",
                AV / "src/aliceVision/fuseCut/CMakeLists.txt",
                AV / "src/aliceVision/mesh/CMakeLists.txt"):
        t = cml.read_text(encoding="utf-8")
        if "fmad=false" in t:
            continue
        def add_fmad(m):
            ind, files = m.group(1), m.group(3).strip()
            return (m.group(0) + NL
                    + ind + "if (ALICEVISION_HAVE_CUDA AND NOT ALICEVISION_HAVE_HIP)" + NL
                    + ind + "    # cheshire: the ports round a*b+c twice, as the CPU reference does (nvcc ignores the clang pragma)" + NL
                    + ind + "    set_source_files_properties(" + files + " PROPERTIES COMPILE_OPTIONS \"--fmad=false\")" + NL
                    + ind + "endif()")
        t2, n = fmad_re.subn(add_fmad, t)
        if n == 0:
            sys.exit(f"no port source list found in {cml}")
        cml.write_text(t2, encoding="utf-8", newline="")

    # 5m. Bundle adjustment: the projection residual's Jacobians without the autodiff passes.
    #     Upstream's projection cost is a DynamicAutoDiffCostFunction (Stride 4) around a functor
    #     that rotates the point with Jets and then calls the already-analytic CostIntrinsicsProject
    #     through DynamicCostFunctionToFunctorTmp; Ceres runs that functor once per 4 derivative
    #     components, so CostIntrinsicsProject::Evaluate computes all its Jacobian blocks 3 to 5
    #     times per residual block per Jacobian. hip/port/sfm_ba/projectionCheshire.hpp has the
    #     reasoning; CHESHIRE_BA_JACOBIANS=autodiff | stride (one pass) | analytic (the chain rule
    #     by hand; the default since 08b091c), CHESHIRE_BA_CHECK=1 evaluates a reference next to it
    #     and reports.
    shutil.copy2(ROOT / "hip" / "port" / "sfm_ba" / "projectionCheshire.hpp",
                 AV / "src/aliceVision/sfm/bundle/costfunctions/projectionCheshire.hpp")
    # its arithmetic without contraction, shared with the device (0.3.7, step 4b)
    shutil.copy2(ROOT / "hip" / "port" / "sfm_ba" / "baArith.hpp",
                 AV / "src/aliceVision/sfm/bundle/costfunctions/baArith.hpp")
    t = bac.read_text(encoding="utf-8")
    if "projectionCheshire.hpp" not in t:
        old = "#include <aliceVision/sfm/bundle/costfunctions/projection.hpp>" + NL
        if t.count(old) != 1:
            sys.exit("projection.hpp include not found once in BundleAdjustmentCeres.cpp")
        t = t.replace(old, old + "#include <aliceVision/sfm/bundle/costfunctions/projectionCheshire.hpp>  // cheshire: step 5m" + NL, 1)
        old = "ceres::CostFunction* costFunction = ProjectionErrorFunctor::createCostFunction(intrinsic, observation);"
        if t.count(old) != 1:
            sys.exit("rig projection createCostFunction call not found once in BundleAdjustmentCeres.cpp")
        t = t.replace(old, "ceres::CostFunction* costFunction = cheshire::createProjectionCost(true, intrinsic, observation);  // cheshire: step 5m", 1)
        old = "ceres::CostFunction* costFunction = ProjectionSimpleErrorFunctor::createCostFunction(intrinsic, observation);"
        if t.count(old) != 1:
            sys.exit("simple projection createCostFunction call not found once in BundleAdjustmentCeres.cpp")
        t = t.replace(old, "ceres::CostFunction* costFunction = cheshire::createProjectionCost(false, intrinsic, observation);  // cheshire: step 5m", 1)
        old = "    ceres::Solve(options, &problem, &summary);" + NL
        if t.count(old) != 1:
            sys.exit("ceres::Solve call not found once in BundleAdjustmentCeres.cpp (5m)")
        t = t.replace(old, old + r"""    // cheshire: the projection cost check, one line per solve (scripts/apply_hip_patch.py, step 5m)
    if (cheshire::baCheckEnabled())
        ALICEVISION_LOG_INFO("cheshire: BA check (" << cheshire::baJacobiansName(cheshire::baJacobiansMode()) << " against " << cheshire::baCheckReferenceName() << "): " << cheshire::baCheckReport());
""".replace("\n", NL), 1)
        bac.write_text(t, encoding="utf-8", newline="")

    # 5n. Incremental SfM, reproducible. hip/port/sfm_ba/deterministic.hpp has the reasoning: a
    #     generator per task instead of one std::mt19937 shared across OpenMP threads, landmark
    #     blocks in one array and an ordering group per block so Ceres never orders by pointer, a
    #     total order in the next-best-views sort, and CHESHIRE_SFM_DETERMINISTIC=1 for one Ceres
    #     thread (CHESHIRE_BA_THREADS=n explicitly; CHESHIRE_SFM_TASK_SEED=0 restores upstream's
    #     shared generator).
    shutil.copy2(ROOT / "hip" / "port" / "sfm_ba" / "deterministic.hpp", AV / "src/aliceVision/sfm/deterministic.hpp")

    re_hpp = AV / "src/aliceVision/sfm/pipeline/ReconstructionEngine.hpp"
    t = re_hpp.read_text(encoding="utf-8")
    if "_cheshireSeed" not in t:
        old = "#include <random>" + NL
        if t.count(old) != 1:
            sys.exit("<random> include not found once in ReconstructionEngine.hpp")
        t = t.replace(old, old + "#include <aliceVision/sfm/deterministic.hpp>  // cheshire: step 5n" + NL, 1)
        old = "    void initRandomSeed(int seed) { _randomNumberGenerator.seed(seed == -1 ? std::random_device()() : seed); }"
        if t.count(old) != 1:
            sys.exit("initRandomSeed not found once in ReconstructionEngine.hpp")
        t = t.replace(old, r"""    void initRandomSeed(int seed)
    {
        // cheshire (step 5n): the effective seed is kept, every task derives its generator from it
        _cheshireSeed = (seed == -1) ? std::random_device()() : static_cast<unsigned>(seed);
        _randomNumberGenerator.seed(_cheshireSeed);
    }""".replace("\n", NL), 1)
        old = "    std::mt19937 _randomNumberGenerator;" + NL
        if t.count(old) != 1:
            sys.exit("_randomNumberGenerator member not found once in ReconstructionEngine.hpp")
        t = t.replace(old, old + "    // cheshire (step 5n): the seed the tasks derive their generators from" + NL
                      + "    unsigned _cheshireSeed = std::mt19937::default_seed;" + NL, 1)
        re_hpp.write_text(t, encoding="utf-8", newline="")

    t = eng.read_text(encoding="utf-8")
    if "cheshire::taskGenerator" not in t:
        # resection: a generator per (view, pass)
        anchor = "    const bool bResection = sfm::SfMLocalizer::localize("
        if t.count(anchor) != 1:
            sys.exit("localize call not found once in ReconstructionEngine_sequentialSfM.cpp")
        i = t.index(anchor)
        j = t.index("_randomNumberGenerator,", i)
        t = (t[:i]
             + "    // cheshire (step 5n): this view's own generator, the same on any thread" + NL
             + "    std::mt19937 cheshireTaskGenerator = cheshire::taskGenerator(_cheshireSeed, 1, viewId, _resectionId);" + NL
             + "    std::mt19937& cheshireGenerator = cheshire::taskSeedEnabled() ? cheshireTaskGenerator : _randomNumberGenerator;" + NL
             + t[i:j] + "cheshireGenerator," + t[j + len("_randomNumberGenerator,"):])
        # triangulation: a generator per (track, pass)
        old = "            multiview::TriangulateNViewLORANSAC(features, Ps, _randomNumberGenerator, X_homogeneous, &inliersIndex, 8.0);"
        if t.count(old) != 1:
            sys.exit("TriangulateNViewLORANSAC call not found once in ReconstructionEngine_sequentialSfM.cpp")
        t = t.replace(old, r"""            // cheshire (step 5n): this track's own generator, the same on any thread
            std::mt19937 cheshireTaskGenerator = cheshire::taskGenerator(_cheshireSeed, 2, trackId, _resectionId);
            std::mt19937& cheshireGenerator = cheshire::taskSeedEnabled() ? cheshireTaskGenerator : _randomNumberGenerator;
            multiview::TriangulateNViewLORANSAC(features, Ps, cheshireGenerator, X_homogeneous, &inliersIndex, 8.0);""".replace("\n", NL), 1)
        # next-best-views: a total order (score, then view id) instead of ties by arrival
        old = "        return std::get<2>(t1) > std::get<2>(t2);"
        if t.count(old) != 1:
            sys.exit("findConnectedViews comparator not found once in ReconstructionEngine_sequentialSfM.cpp")
        t = t.replace(old, "        // cheshire (step 5n): ties by view id, not by the order the threads finished in" + NL
                      + "        return std::get<2>(t1) != std::get<2>(t2) ? std::get<2>(t1) > std::get<2>(t2) : std::get<0>(t1) < std::get<0>(t2);", 1)
        eng.write_text(t, encoding="utf-8", newline="")

    bah = AV / "src/aliceVision/sfm/bundle/BundleAdjustmentCeres.hpp"
    t = bah.read_text(encoding="utf-8")
    if "OrderedBlocks" not in t:
        old = "#include <aliceVision/sfm/bundle/BundleAdjustment.hpp>" + NL
        if t.count(old) != 1:
            sys.exit("BundleAdjustment.hpp include not found once in BundleAdjustmentCeres.hpp")
        t = t.replace(old, old + "#include <aliceVision/sfm/deterministic.hpp>  // cheshire: step 5n" + NL, 1)
        old = "    std::map<IndexT, std::array<double, 3>> _landmarksBlocks;" + NL
        if t.count(old) != 1:
            sys.exit("_landmarksBlocks member not found once in BundleAdjustmentCeres.hpp")
        t = t.replace(old, "    cheshire::OrderedBlocks<std::array<double, 3>> _landmarksBlocks;  // cheshire (step 5n): one array, key order" + NL, 1)
        old = "    ceres::ParameterBlockOrdering _linearSolverOrdering;" + NL
        if t.count(old) != 1:
            sys.exit("_linearSolverOrdering member not found once in BundleAdjustmentCeres.hpp")
        t = t.replace(old, old + r"""
    // cheshire (step 5n): one ordering group per parameter block, numbered by key, so the order
    // Ceres eliminates in and lays the reduced camera system out in is the key order and not the
    // address order of std::set<double*>. Poses from 1, rig sub-poses from 1e6, intrinsics from
    // 2e6, distortions from 3e6, the shared fake distortion block at 4e6.
    std::map<IndexT, int> _cheshirePoseGroup;
    std::map<IndexT, int> _cheshireIntrinsicGroup;
    std::map<std::pair<IndexT, IndexT>, int> _cheshireRigGroup;
    int cheshirePoseGroup(IndexT poseId) const { return _cheshirePoseGroup.at(poseId); }
    int cheshireIntrinsicGroup(IndexT intrinsicId) const { return _cheshireIntrinsicGroup.at(intrinsicId); }
    int cheshireDistortionGroup(IndexT intrinsicId, bool fake) const { return fake ? 4000000 : 1000000 + _cheshireIntrinsicGroup.at(intrinsicId); }
    int cheshireRigGroup(IndexT rigId, IndexT subPoseId)
    {
        int& g = _cheshireRigGroup[std::make_pair(rigId, subPoseId)];
        if (g == 0)
            g = 1000000 + static_cast<int>(_cheshireRigGroup.size());
        return g;
    }
""".replace("\n", NL), 1)
        bah.write_text(t, encoding="utf-8", newline="")

    t = bac.read_text(encoding="utf-8")
    if "_cheshirePoseGroup" not in t:
        old = "    // clear previously computed data" + NL + "    resetProblem();" + NL
        if t.count(old) != 1:
            sys.exit("createProblem's resetProblem call not found once in BundleAdjustmentCeres.cpp")
        t = t.replace(old, old + r"""
    // cheshire (step 5n): landmark blocks in one array, and an ordering group per block by key
    _landmarksBlocks.reserve(sfmData.getLandmarks().size());
    {
        int g = 1;
        for (const auto& [poseId, pose] : sfmData.getPoses().valueRange())
            _cheshirePoseGroup[poseId] = g++;
        g = 2000000;
        for (const auto& [intrinsicId, intrinsicPtr] : sfmData.getIntrinsics())
            _cheshireIntrinsicGroup[intrinsicId] = g++;
    }
""".replace("\n", NL), 1)
        old = "    _linearSolverOrdering.Clear();" + NL
        if t.count(old) != 1:
            sys.exit("_linearSolverOrdering.Clear not found once in BundleAdjustmentCeres.cpp")
        t = t.replace(old, old + "    _cheshirePoseGroup.clear();  // cheshire: step 5n" + NL
                      + "    _cheshireIntrinsicGroup.clear();" + NL + "    _cheshireRigGroup.clear();" + NL, 1)
        for old, new, n in (
            ("_linearSolverOrdering.AddElementToGroup(poseBlockPtr, 1);",
             "_linearSolverOrdering.AddElementToGroup(poseBlockPtr, cheshirePoseGroup(view.getPoseId()));  // cheshire: step 5n", 2),
            ("_linearSolverOrdering.AddElementToGroup(intrinsicBlockPtr, 2);",
             "_linearSolverOrdering.AddElementToGroup(intrinsicBlockPtr, cheshireIntrinsicGroup(intrinsicId));  // cheshire: step 5n", 2),
            ("_linearSolverOrdering.AddElementToGroup(distortionBlockPtr, 2);",
             "_linearSolverOrdering.AddElementToGroup(distortionBlockPtr, cheshireDistortionGroup(intrinsicId, distortionBlockPtr == fakeDistortionBlockPtr));  // cheshire: step 5n", 2),
            ("_linearSolverOrdering.AddElementToGroup(rigBlockPtr, 1);",
             "_linearSolverOrdering.AddElementToGroup(rigBlockPtr, cheshireRigGroup(view.getRigId(), view.getSubPoseId()));  // cheshire: step 5n", 1),
            ("_linearSolverOrdering.AddElementToGroup(poseBlockPtrs[frameIdx-firstViewWithPose], 1);",
             "_linearSolverOrdering.AddElementToGroup(poseBlockPtrs[frameIdx-firstViewWithPose], cheshirePoseGroup(poseIdsVec.at(frameIdx)));  // cheshire: step 5n", 1),
        ):
            if t.count(old) != n:
                sys.exit(f"expected {n} of: {old}")
            t = t.replace(old, new)
        # the reference pose's group needs its id where only the pointer was kept
        old = "        double * referencePoseBlockPtr = nullptr;" + NL
        if t.count(old) != 1:
            sys.exit("referencePoseBlockPtr declaration not found once in BundleAdjustmentCeres.cpp")
        t = t.replace(old, old + "        IndexT cheshireReferencePoseId = UndefinedIndexT;  // cheshire: step 5n" + NL, 1)
        old = "            referencePoseBlockPtr = _posesBlocks.at(refview.getPoseId()).data();" + NL
        if t.count(old) != 1:
            sys.exit("referencePoseBlockPtr assignment not found once in BundleAdjustmentCeres.cpp")
        t = t.replace(old, old + "            cheshireReferencePoseId = refview.getPoseId();  // cheshire: step 5n" + NL, 1)
        old = "_linearSolverOrdering.AddElementToGroup(referencePoseBlockPtr, 1);"
        if t.count(old) != 1:
            sys.exit("reference pose AddElementToGroup not found once in BundleAdjustmentCeres.cpp")
        t = t.replace(old, "_linearSolverOrdering.AddElementToGroup(referencePoseBlockPtr, cheshirePoseGroup(cheshireReferencePoseId));  // cheshire: step 5n", 1)
        # the thread count Ceres gets
        for old in ("    solverOptions.num_threads = _ceresOptions.nbThreads;", "    solverOptions.num_linear_solver_threads = _ceresOptions.nbThreads;"):
            if t.count(old) != 1:
                sys.exit(f"not found once: {old}")
            t = t.replace(old, old.replace("_ceresOptions.nbThreads", "cheshire::baThreads(_ceresOptions.nbThreads)") + "  // cheshire: step 5n", 1)
        bac.write_text(t, encoding="utf-8", newline="")

    # 5o. What a bundle adjustment costs around Ceres' Solve. The 5i profile is Ceres' own clock;
    #     adjust() also builds the Problem (a cost function and four ordering-group inserts per
    #     observation), evaluates every landmark residual twice for two log lines, writes the
    #     solution back and destroys the Problem. CHESHIRE_BA_PROFILE=1 now prints those phases
    #     too ("cheshire: BA adjust: ..."), and the two log-only evaluations are skipped unless
    #     CHESHIRE_BA_LOG_COST=1: they are a full single-threaded residual pass each and feed
    #     nothing but "landmarksBlocks cost".
    t = bac.read_text(encoding="utf-8")
    if "cheshireAdjustClock" not in t:
        old = ("    problemOptions.evaluation_callback = this;" + NL
               + "    ceres::Problem problem(problemOptions);" + NL
               + "    createProblem(sfmData, refineOptions, problem, landmarksBlockIds, temporalConstraintBlockIds);" + NL)
        if t.count(old) != 1:
            sys.exit("Problem creation not found once in adjust()")
        t = t.replace(old, "    problemOptions.evaluation_callback = this;" + NL + r"""    // cheshire (step 5o): the phases around Ceres' Solve, printed with CHESHIRE_BA_PROFILE=1. The
    // guard is declared before the Problem so its destructor runs after the Problem's and times it.
    static const bool cheshireBaProfile = ::cheshire::env::flag("CHESHIRE_BA_PROFILE");   // ::, not sfm::cheshire
    static const bool cheshireBaLogCost = ::cheshire::env::flag("CHESHIRE_BA_LOG_COST");
    using cheshireAdjustClock = std::chrono::steady_clock;
    struct CheshireDestroyTimer
    {
        bool on;
        cheshireAdjustClock::time_point t;
        ~CheshireDestroyTimer()
        {
            if (on)
                ALICEVISION_LOG_INFO("cheshire: BA adjust: destroy " << std::chrono::duration<double>(cheshireAdjustClock::now() - t).count() << " s");
        }
    } cheshireDestroyTimer{false, cheshireAdjustClock::now()};
    const cheshireAdjustClock::time_point cheshireT0 = cheshireAdjustClock::now();
    ceres::Problem problem(problemOptions);
    createProblem(sfmData, refineOptions, problem, landmarksBlockIds, temporalConstraintBlockIds);
    const double cheshireBuildS = std::chrono::duration<double>(cheshireAdjustClock::now() - cheshireT0).count();
    const cheshireAdjustClock::time_point cheshireT1 = cheshireAdjustClock::now();
""".replace("\n", NL), 1)
        # the two log-only evaluations: the post-solve one first, its text is a substring of the pre-solve one once patched
        post = ('    ALICEVISION_LOG_INFO("landmarksBlockIds : " << landmarksBlockIds.size());' + NL
                + "    evaluateOptions.residual_blocks = landmarksBlockIds;" + NL
                + "    problem.Evaluate(evaluateOptions, &cost, NULL, NULL, NULL);" + NL
                + '    ALICEVISION_LOG_INFO("landmarksBlocks cost : " << cost);' + NL
                + NL
                + "    if (temporalConstraintBlockIds.size() != 0)" + NL
                + "    {" + NL
                + "        evaluateOptions.residual_blocks = temporalConstraintBlockIds;" + NL
                + "        problem.Evaluate(evaluateOptions, &cost, NULL, NULL, NULL);" + NL
                + '        ALICEVISION_LOG_INFO("temporalConstraintBlocks cost : " << cost);' + NL
                + "    }" + NL)
        if t.count(post) != 1:
            sys.exit("post-solve evaluation block not found once in adjust()")
        t = t.replace(post, ("    if (cheshireBaLogCost)  // cheshire (step 5o)" + NL + "    {" + NL + post + "    }" + NL
                             + "    const double cheshireEval2S = std::chrono::duration<double>(cheshireAdjustClock::now() - cheshireT3).count();" + NL), 1)
        pre = ('    ALICEVISION_LOG_INFO("landmarksBlockIds : " << landmarksBlockIds.size());' + NL
               + "    ceres::Problem::EvaluateOptions evaluateOptions;" + NL
               + "    evaluateOptions.residual_blocks = landmarksBlockIds;" + NL
               + "    double cost;" + NL
               + "    problem.Evaluate(evaluateOptions, &cost, NULL, NULL, NULL);" + NL
               + '    ALICEVISION_LOG_INFO("landmarksBlocks cost : " << cost);' + NL
               + NL
               + "    if (temporalConstraintBlockIds.size() != 0)" + NL
               + "    {" + NL
               + "        evaluateOptions.residual_blocks = temporalConstraintBlockIds;" + NL
               + "        problem.Evaluate(evaluateOptions, &cost, NULL, NULL, NULL);" + NL
               + '        ALICEVISION_LOG_INFO("temporalConstraintBlocks cost : " << cost);' + NL
               + "    }" + NL)
        if t.count(pre) != 1:
            sys.exit("pre-solve evaluation block not found once in adjust()")
        t = t.replace(pre, ("    ceres::Problem::EvaluateOptions evaluateOptions;" + NL
                            + "    double cost = 0.0;" + NL
                            + "    if (cheshireBaLogCost)  // cheshire (step 5o): a full residual pass for a log line, off unless asked" + NL
                            + "    {" + NL
                            + '    ALICEVISION_LOG_INFO("landmarksBlockIds : " << landmarksBlockIds.size());' + NL
                            + "    evaluateOptions.residual_blocks = landmarksBlockIds;" + NL
                            + "    problem.Evaluate(evaluateOptions, &cost, NULL, NULL, NULL);" + NL
                            + '    ALICEVISION_LOG_INFO("landmarksBlocks cost : " << cost);' + NL
                            + NL
                            + "    if (temporalConstraintBlockIds.size() != 0)" + NL
                            + "    {" + NL
                            + "        evaluateOptions.residual_blocks = temporalConstraintBlockIds;" + NL
                            + "        problem.Evaluate(evaluateOptions, &cost, NULL, NULL, NULL);" + NL
                            + '        ALICEVISION_LOG_INFO("temporalConstraintBlocks cost : " << cost);' + NL
                            + "    }" + NL
                            + "    }" + NL
                            + "    const double cheshireEval1S = std::chrono::duration<double>(cheshireAdjustClock::now() - cheshireT1).count();" + NL), 1)
        old = "    ceres::Solve(options, &problem, &summary);" + NL
        if t.count(old) != 1:
            sys.exit("ceres::Solve not found once in adjust() (5o)")
        t = t.replace(old, ("    const cheshireAdjustClock::time_point cheshireT2 = cheshireAdjustClock::now();" + NL + old
                            + "    const double cheshireSolveS = std::chrono::duration<double>(cheshireAdjustClock::now() - cheshireT2).count();" + NL
                            + "    const cheshireAdjustClock::time_point cheshireT3 = cheshireAdjustClock::now();" + NL), 1)
        old = "    updateFromSolution(sfmData, refineOptions);" + NL
        if t.count(old) != 1:
            sys.exit("updateFromSolution call not found once in adjust()")
        t = t.replace(old, "    const cheshireAdjustClock::time_point cheshireT4 = cheshireAdjustClock::now();" + NL + old, 1)
        old = '    ALICEVISION_LOG_INFO("BundleAdjustmentCeres::adjust end");' + NL
        if t.count(old) != 1:
            sys.exit("adjust end log not found once")
        t = t.replace(old, r"""    if (cheshireBaProfile)
    {
        ALICEVISION_LOG_INFO("cheshire: BA adjust: build " << cheshireBuildS << " s, log evaluations " << cheshireEval1S + cheshireEval2S
                             << " s, solve " << cheshireSolveS << " s (Ceres preprocessor " << summary.preprocessor_time_in_seconds << ", minimizer "
                             << summary.minimizer_time_in_seconds << ", postprocessor " << summary.postprocessor_time_in_seconds << "), update "
                             << std::chrono::duration<double>(cheshireAdjustClock::now() - cheshireT4).count() << " s; " << summary.num_residual_blocks
                             << " residual blocks");
        cheshireDestroyTimer.on = true;
        cheshireDestroyTimer.t = cheshireAdjustClock::now();
    }
""".replace("\n", NL) + old, 1)
        if "#include <chrono>" not in t:
            inc0 = t.index("#include")
            t = t[:inc0] + "#include <chrono>  // cheshire: step 5o" + NL + t[inc0:]
        bac.write_text(t, encoding="utf-8", newline="")

    # 5p. The problem build, measured by 5o at 9.2 s of a 27 s bundle-adjustment budget on 41 views
    #     (68 solves). Upstream adds every parameter block of every observation to the Ceres
    #     ordering - four AddElementToGroup calls per observation, each a std::map find over all
    #     the blocks, on a block that is almost always already there. Now a block enters the
    #     ordering once (an unordered_set of pointers says whether it has). And the cost functions'
    #     parameter-block-size vectors are reserved before the push_backs.
    t = bah.read_text(encoding="utf-8")
    if "_cheshireOrdered" not in t:
        old = "#include <memory>" + NL
        if t.count(old) != 1:
            sys.exit("<memory> include not found once in BundleAdjustmentCeres.hpp")
        t = t.replace(old, old + "#include <unordered_set>  // cheshire: step 5p" + NL, 1)
        old = "    int cheshireRigGroup(IndexT rigId, IndexT subPoseId)" + NL
        if t.count(old) != 1:
            sys.exit("cheshireRigGroup not found once in BundleAdjustmentCeres.hpp")
        t = t.replace(old, r"""    // cheshire (step 5p): a block enters the ordering once
    std::unordered_set<const double*> _cheshireOrdered;
    void cheshireOrder(double* block, int group)
    {
        if (_cheshireOrdered.insert(block).second)
            _linearSolverOrdering.AddElementToGroup(block, group);
    }
""".replace("\n", NL) + old, 1)
        bah.write_text(t, encoding="utf-8", newline="")

    t = bac.read_text(encoding="utf-8")
    if "cheshireOrder(" not in t:
        n = t.count("_linearSolverOrdering.AddElementToGroup(")
        if n != 10:
            sys.exit(f"expected 10 AddElementToGroup calls in BundleAdjustmentCeres.cpp, found {n}")
        t = t.replace("_linearSolverOrdering.AddElementToGroup(", "cheshireOrder(")
        old = "    _cheshireRigGroup.clear();" + NL
        if t.count(old) != 1:
            sys.exit("_cheshireRigGroup.clear not found once in BundleAdjustmentCeres.cpp")
        t = t.replace(old, old + "    _cheshireOrdered.clear();  // cheshire: step 5p" + NL, 1)
        bac.write_text(t, encoding="utf-8", newline="")

    ip = AV / "src/aliceVision/sfm/bundle/costfunctions/intrinsicsProject.hpp"
    t = ip.read_text(encoding="utf-8")
    if "cheshire: step 5p" not in t:
        old = "        mutable_parameter_block_sizes()->push_back(intrinsics->getParametersSize());" + NL
        if t.count(old) != 1:
            sys.exit("CostIntrinsicsProject push_back not found once")
        t = t.replace(old, "        mutable_parameter_block_sizes()->reserve(3);  // cheshire: step 5p" + NL + old, 1)
        ip.write_text(t, encoding="utf-8", newline="")

    # 5q. The problem build, lean. Per observation upstream did nine std::map lookups (view, pose,
    #     intrinsic and distortion blocks, the intrinsic object), a shared_ptr copy, a heap-allocated
    #     std::vector for four pointers, and Ceres' safety checks (a sort of the pointers and a
    #     duplicate scan); measured by 5o at about 2 us per residual block, 9.2 s of 27 s on 41 views.
    #     Now: the per-view blocks are looked up once per view per solve (an unordered_map filled on
    #     first use, which also enters them into the ordering), the landmark enters the ordering once,
    #     the four pointers go through Ceres' array overload, and the problem is built with
    #     disable_all_safety_checks (the problem is well-formed by construction).
    t = bac.read_text(encoding="utf-8")
    if "CheshireViewBlocks" not in t:
        old = "    problemOptions.evaluation_callback = this;" + NL
        if t.count(old) != 1:
            sys.exit("evaluation_callback line not found once (5q)")
        t = t.replace(old, old + "    problemOptions.disable_all_safety_checks = true;  // cheshire (step 5q): the problem is well-formed by construction" + NL, 1)
        sig = "void BundleAdjustmentCeres::addLandmarksToProblem("
        if t.count(sig) != 1:
            sys.exit("addLandmarksToProblem definition not found once")
        i = t.index(sig)
        j = t.index("{" + NL, i) + len("{" + NL)
        t = t[:j] + """    // cheshire (step 5q): what an observation needs of its view, looked up once per view per solve
    struct CheshireViewBlocks
    {
        const sfmData::View* view = nullptr;
        IndexT intrinsicId = UndefinedIndexT;
        double* pose = nullptr;
        double* intrinsic = nullptr;
        double* distortion = nullptr;
        std::shared_ptr<IntrinsicBase> intrinsicObject;
        bool ok = false;
    };
    std::unordered_map<IndexT, CheshireViewBlocks> cheshireViews;
    cheshireViews.reserve(sfmData.getViews().size());
""".replace("\n", NL) + t[j:]
        old = "        _allParametersBlocks.push_back(landmarkBlockPtr);" + NL
        if t.count(old) != 1:
            sys.exit("_allParametersBlocks.push_back(landmarkBlockPtr) not found once")
        t = t.replace(old, old + "        if (_ceresOptions.useParametersOrdering)  // cheshire (step 5q): once per landmark, not per observation" + NL
                      + "            cheshireOrder(landmarkBlockPtr, 0);" + NL, 1)
        old = ("            const sfmData::View& view = sfmData.getView(viewId);" + NL
               + "            const IndexT intrinsicId = view.getIntrinsicId();" + NL)
        if t.count(old) != 1:
            sys.exit("observation view lookup not found once")
        i = t.index(old)
        end_marker = ("                cheshireOrder(distortionBlockPtr, cheshireDistortionGroup(intrinsicId, distortionBlockPtr == fakeDistortionBlockPtr));  // cheshire: step 5n" + NL
                      + "            }" + NL)
        k = t.index(end_marker, i)
        if t.count(end_marker) != 1:
            sys.exit("distortion ordering line count unexpected (5q)")
        k += len(end_marker)
        t = t[:i] + """            // cheshire (step 5q): one lookup per view per solve instead of nine per observation
            auto cheshireViewIt = cheshireViews.find(viewId);
            if (cheshireViewIt == cheshireViews.end())
            {
                CheshireViewBlocks e;
                e.view = &sfmData.getView(viewId);
                e.intrinsicId = e.view->getIntrinsicId();
                e.ok = sfmData.isPoseAndIntrinsicDefined(*e.view);
                if (!e.ok)
                {
                    ALICEVISION_LOG_ERROR("We should not have an undefined pose here");
                }
                else if (sfmData.getAbsolutePose(e.view->getPoseId()).getState() == EEstimatorParameterState::IGNORED)
                {
                    ALICEVISION_LOG_ERROR("We should not have an ignored pose here");
                    e.ok = false;
                }
                if (e.ok)
                {
                    e.pose = _posesBlocks.at(e.view->getPoseId()).data();
                    e.intrinsic = _intrinsicsBlocks.at(e.intrinsicId).data();
                    e.intrinsicObject = _intrinsicObjects[e.intrinsicId];
                    e.distortion = fakeDistortionBlockPtr;
                    if (_distortionsBlocks.find(e.intrinsicId) != _distortionsBlocks.end())
                        e.distortion = _distortionsBlocks.at(e.intrinsicId).data();
                    if (_ceresOptions.useParametersOrdering)
                    {
                        cheshireOrder(e.pose, cheshirePoseGroup(e.view->getPoseId()));
                        cheshireOrder(e.intrinsic, cheshireIntrinsicGroup(e.intrinsicId));
                        cheshireOrder(e.distortion, cheshireDistortionGroup(e.intrinsicId, e.distortion == fakeDistortionBlockPtr));
                    }
                }
                cheshireViewIt = cheshireViews.emplace(viewId, e).first;
            }
            const CheshireViewBlocks& cheshireView = cheshireViewIt->second;
            if (!cheshireView.ok)
                continue;
            const sfmData::View& view = *cheshireView.view;
            const IndexT intrinsicId = cheshireView.intrinsicId;
            double* poseBlockPtr = cheshireView.pose;
            double* intrinsicBlockPtr = cheshireView.intrinsic;
            const std::shared_ptr<IntrinsicBase>& intrinsic = cheshireView.intrinsicObject;
            double* distortionBlockPtr = cheshireView.distortion;
""".replace("\n", NL) + t[k:]
        old = ("                std::vector<double*> params;" + NL
               + "                params.push_back(intrinsicBlockPtr);" + NL
               + "                params.push_back(distortionBlockPtr);" + NL
               + "                params.push_back(poseBlockPtr);" + NL
               + "                params.push_back(landmarkBlockPtr);" + NL
               + NL
               + "                ceres::ResidualBlockId blockId = problem.AddResidualBlock(costFunction, weightedLossFunction, params);" + NL)
        if t.count(old) != 1:
            sys.exit("simple-case params block not found once (5q)")
        t = t.replace(old, ("                double* params[4] = {intrinsicBlockPtr, distortionBlockPtr, poseBlockPtr, landmarkBlockPtr};  // cheshire (step 5q): no vector per observation" + NL
                            + "                ceres::ResidualBlockId blockId = problem.AddResidualBlock(costFunction, weightedLossFunction, params, 4);" + NL), 1)
        if "#include <unordered_map>" not in t:
            inc0 = t.index("#include")
            t = t[:inc0] + "#include <unordered_map>  // cheshire: step 5q" + NL + t[inc0:]
        bac.write_text(t, encoding="utf-8", newline="")

    # 5r. A Problem that lives across solves. hip/port/sfm_ba/persistent.inc has the reasoning and
    #     the sync; the engine keeps one BundleAdjustmentCeres for the whole reconstruction and
    #     each adjust() applies the delta. CHESHIRE_BA_PERSIST=0 restores the rebuild,
    #     CHESHIRE_BA_PERSIST_CHECK=1 verifies the residual set against the scene after every sync.
    shutil.copy2(ROOT / "hip" / "port" / "sfm_ba" / "persistent.inc", AV / "src/aliceVision/sfm/bundle/persistent.inc")

    t = bah.read_text(encoding="utf-8")
    if "_cheshireProblem" not in t:
        old = "        bool useParametersOrdering = true;" + NL
        if t.count(old) != 1:
            sys.exit("useParametersOrdering option not found once in BundleAdjustmentCeres.hpp")
        t = t.replace(old, old + "        bool cheshirePersist = true;  // cheshire (step 5r): keep the Problem across solves; the engine turns it off under the local strategy" + NL, 1)
        old = "    bool adjust(sfmData::SfMData& sfmData, ERefineOptions refineOptions = REFINE_ALL);" + NL
        if t.count(old) != 1:
            sys.exit("adjust declaration not found once in BundleAdjustmentCeres.hpp")
        t = t.replace(old, old + "    void setOptions(const CeresOptions& options);  // cheshire (step 5r): new solver options for a bundle adjuster kept across solves" + NL, 1)
        old = "    int cheshireRigGroup(IndexT rigId, IndexT subPoseId)" + NL
        if t.count(old) != 1:
            sys.exit("cheshireRigGroup not found once in BundleAdjustmentCeres.hpp (5r)")
        t = t.replace(old, r"""    // cheshire (step 5r): the Problem that lives across solves (persistent.inc)
    struct CheshireObs
    {
        IndexT viewId;
        ceres::ResidualBlockId id;
    };
    struct CheshireLandmarkRec
    {
        double* block = nullptr;  // its slot in _landmarksBlocks; no map lookup per landmark per solve
        bool active = false;
        bool constant = false;
        std::vector<CheshireObs> obs;
    };
    std::unique_ptr<ceres::Problem> _cheshireProblem;
    std::map<IndexT, CheshireLandmarkRec> _cheshireLandmarkRecs;
    std::size_t _cheshireSlab = 0;
    bool cheshirePersistAllowed(const sfmData::SfMData& sfmData, ERefineOptions refineOptions) const;
    void cheshireDropPersistent();
    bool cheshirePersistentBuild(const sfmData::SfMData& sfmData, ERefineOptions refineOptions, std::vector<ceres::ResidualBlockId>& landmarksBlockIds);
    void cheshirePersistCheck(const sfmData::SfMData& sfmData, const ceres::Problem& problem, bool preSync) const;
""".replace("\n", NL) + old, 1)
        bah.write_text(t, encoding="utf-8", newline="")

    t = bac.read_text(encoding="utf-8")
    if "cheshirePersistentBuild" not in t:
        # the block vectors must keep their buffers: the Problem holds their pointers across solves,
        # and "block = intrinsicPtr->getParameters()" move-assigns a fresh buffer under them
        old = "        intrinsicBlock = intrinsicPtr->getParameters();" + NL
        if t.count(old) != 1:
            sys.exit("intrinsic block assignment not found once (5r)")
        t = t.replace(old, ("        {" + NL
                            + "            // cheshire (step 5r): in place - a persistent Problem holds this vector's pointer" + NL
                            + "            const std::vector<double> cheshireParams = intrinsicPtr->getParameters();" + NL
                            + "            if (intrinsicBlock.size() == cheshireParams.size())" + NL
                            + "                std::copy(cheshireParams.begin(), cheshireParams.end(), intrinsicBlock.begin());" + NL
                            + "            else" + NL
                            + "                intrinsicBlock = cheshireParams;" + NL
                            + "        }" + NL), 1)
        old = "                distortionBlock = distortion->getParameters();" + NL
        if t.count(old) != 1:
            sys.exit("distortion block assignment not found once (5r)")
        t = t.replace(old, ("                {" + NL
                            + "                    // cheshire (step 5r): in place, as above" + NL
                            + "                    const std::vector<double>& cheshireParams = distortion->getParameters();" + NL
                            + "                    if (distortionBlock.size() == cheshireParams.size())" + NL
                            + "                        std::copy(cheshireParams.begin(), cheshireParams.end(), distortionBlock.begin());" + NL
                            + "                    else" + NL
                            + "                        distortionBlock = cheshireParams;" + NL
                            + "                }" + NL), 1)
        old = "    _intrinsicObjects[intrinsicId].reset(intrinsicPtr->clone());" + NL
        if t.count(old) != 1:
            sys.exit("intrinsic clone not found once in BundleAdjustmentCeres.cpp")
        t = t.replace(old, ("    if (!_intrinsicObjects[intrinsicId])  // cheshire (step 5r): kept across solves; PrepareForEvaluation keeps its parameters at the blocks" + NL
                            + "        _intrinsicObjects[intrinsicId].reset(intrinsicPtr->clone());" + NL), 1)
        old = ("    const cheshireAdjustClock::time_point cheshireT0 = cheshireAdjustClock::now();" + NL
               + "    ceres::Problem problem(problemOptions);" + NL
               + "    createProblem(sfmData, refineOptions, problem, landmarksBlockIds, temporalConstraintBlockIds);" + NL)
        if t.count(old) != 1:
            sys.exit("adjust problem creation not found once (5r)")
        t = t.replace(old, r"""    const cheshireAdjustClock::time_point cheshireT0 = cheshireAdjustClock::now();
    // cheshire (step 5r): the persistent Problem when the scene allows it, else the rebuild
    std::unique_ptr<ceres::Problem> cheshireLocalProblem;
    ceres::Problem* cheshireProblemPtr = nullptr;
    if (cheshirePersistAllowed(sfmData, refineOptions) && cheshirePersistentBuild(sfmData, refineOptions, landmarksBlockIds))
        cheshireProblemPtr = _cheshireProblem.get();
    else
    {
        cheshireDropPersistent();
        cheshireLocalProblem = std::make_unique<ceres::Problem>(problemOptions);
        createProblem(sfmData, refineOptions, *cheshireLocalProblem, landmarksBlockIds, temporalConstraintBlockIds);
        cheshireProblemPtr = cheshireLocalProblem.get();
    }
    ceres::Problem& problem = *cheshireProblemPtr;
""".replace("\n", NL), 1)
        old = "            sfmData::Landmark& landmark = sfmData.getLandmarks().at(idLandmark);" + NL
        if t.count(old) != 1:
            sys.exit("landmark write-back lookup not found once (5r)")
        t = t.replace(old, r"""            // cheshire (step 5r): the persistent slab keeps slots of landmarks the scene has dropped
            const auto cheshireLandmarkIt = sfmData.getLandmarks().find(idLandmark);
            if (cheshireLandmarkIt == sfmData.getLandmarks().end())
                continue;
            sfmData::Landmark& landmark = cheshireLandmarkIt->second;
""".replace("\n", NL), 1)
        t = t.rstrip() + NL + NL + '#include "aliceVision/sfm/bundle/persistent.inc"  // cheshire: step 5r' + NL
        bac.write_text(t, encoding="utf-8", newline="")

    eh = AV / "src/aliceVision/sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.hpp"
    t = eh.read_text(encoding="utf-8")
    if "_cheshireBA" not in t:
        old = "    IndexT _resectionId;" + NL
        if t.count(old) != 1:
            sys.exit("_resectionId member not found once in ReconstructionEngine_sequentialSfM.hpp")
        t = t.replace(old, old + "    // cheshire (step 5r): one bundle adjuster for the whole reconstruction; its Problem lives across solves" + NL
                      + "    std::shared_ptr<BundleAdjustmentCeres> _cheshireBA;" + NL, 1)
        old = "class ReconstructionEngine_sequentialSfM"
        if t.count(old) < 1:
            sys.exit("engine class declaration not found")
        i = t.index(old)
        t = t[:i] + "class BundleAdjustmentCeres;  // cheshire: step 5r" + NL + NL + t[i:]
        eh.write_text(t, encoding="utf-8", newline="")

    t = eng.read_text(encoding="utf-8")
    if "_cheshireBA" not in t:
        old = "    BundleAdjustmentCeres BA(options, _params.minNbCamerasToRefinePrincipalPoint);" + NL
        if t.count(old) != 1:
            sys.exit("BA construction not found once in ReconstructionEngine_sequentialSfM.cpp")
        t = t.replace(old, r"""    // cheshire (step 5r): the same bundle adjuster every time, so its Problem can live across solves;
    // persistence pays only while every landmark is active (persistent.inc), so the local strategy turns it off
    options.cheshirePersist = !enableLocalStrategy;
    if (!_cheshireBA)
        _cheshireBA = std::make_shared<BundleAdjustmentCeres>(options, _params.minNbCamerasToRefinePrincipalPoint);
    else
        _cheshireBA->setOptions(options);
    BundleAdjustmentCeres& BA = *_cheshireBA;
""".replace("\n", NL), 1)
        eng.write_text(t, encoding="utf-8", newline="")

    # 7a (0.3.7). A bundle-adjustment solver of Cheshire's own, step 1: shadow mode
    #     (docs/notes/ba-own-solver.md). hip/port/sfm_ba/ownSolver.hpp walks the ceres::Problem built above
    #     and solves it with Ceres' own algorithm specialised for this shape: the trust-region LM with
    #     Jacobi scaling, the Huber corrector, bounds with the projected Armijo line search, and landmarks
    #     eliminated by Schur complement (dense LLT or Eigen's SimplicialLDLT with AMD, as AliceVision's
    #     DENSE_SCHUR / SPARSE_SCHUR choose). Every residual block is evaluated by its own CostFunction.
    #     CHESHIRE_BA_SHADOW=1 runs it in place before Ceres, keeps its result, restores the starting
    #     values, lets Ceres solve as always and logs one comparison line per solve; =2 adds both
    #     trajectories when they part; =3 is the control (Ceres on one thread as the shadow); =4 the
    #     reverse (the solver's result is kept, so its trajectory drives and Ceres is the shadow). Off,
    #     nothing changes.
    shutil.copy2(ROOT / "hip" / "port" / "sfm_ba" / "ownSolver.hpp",
                 AV / "src/aliceVision/sfm/bundle/costfunctions/ownSolver.hpp")
    bac7 = AV / "src/aliceVision/sfm/bundle/BundleAdjustmentCeres.cpp"
    t = bac7.read_text(encoding="utf-8")
    if "ownSolver.hpp" not in t:
        inc = "#include <aliceVision/sfm/bundle/costfunctions/projectionCheshire.hpp>  // cheshire: step 5m" + NL
        if t.count(inc) != 1:
            sys.exit("the step 5m include not found once in BundleAdjustmentCeres.cpp (7a)")
        t = t.replace(inc, inc + "#include <aliceVision/sfm/bundle/costfunctions/ownSolver.hpp>  // cheshire: step 7a" + NL, 1)
        old = ("    // solve BA" + NL + "    ceres::Solver::Summary summary;" + NL
               + "    const cheshireAdjustClock::time_point cheshireT2 = cheshireAdjustClock::now();" + NL
               + "    ceres::Solve(options, &problem, &summary);" + NL
               + "    const double cheshireSolveS = std::chrono::duration<double>(cheshireAdjustClock::now() - cheshireT2).count();" + NL)
        if t.count(old) != 1:
            sys.exit("the Solve call not found once in BundleAdjustmentCeres.cpp (7a)")
        t = t.replace(old, STEP7A_PRE.replace("\n", NL) + old + STEP7A_POST.replace("\n", NL), 1)
    bac7.write_text(t, encoding="utf-8", newline="")

    # 7b (0.3.7). The solver in place of Ceres, the default (CHESHIRE_BA_SOLVER=ceres for Ceres): every
    #     DENSE_SCHUR / SPARSE_SCHUR solve it covers goes to cheshire::own::solveInstead, which solves it and
    #     fills Ceres' Summary; the rest (and every solve in shadow mode) goes to ceres::Solve as before.
    bac7b = AV / "src/aliceVision/sfm/bundle/BundleAdjustmentCeres.cpp"
    t = bac7b.read_text(encoding="utf-8")
    if "step 7b" not in t:
        old = "    ceres::Solve(options, &problem, &summary);" + NL
        if t.count(old) != 1:
            sys.exit("the Solve call not found once in BundleAdjustmentCeres.cpp (7b)")
        t = t.replace(old, STEP7B.replace("\\n", NL), 1)
    bac7b.write_text(t, encoding="utf-8", newline="")

    # 7c (0.3.7). Incremental SfM's resection without races (upstream resects in parallel, applies each
    #     result at once while the other threads read the same scene, and lets a new camera's first views
    #     write its intrinsics while the others clone them): resect in parallel against the scene as it
    #     was, apply in view order, new cameras' first views one at a time after; the HTML report under a
    #     lock. The False Door (5 cameras) crashed there once with the faster solver, 2026-09-28.
    eng7c = AV / "src/aliceVision/sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.cpp"
    t = eng7c.read_text(encoding="utf-8")
    if "step 7c" not in t:
        for old, new in ((STEP7C_LOOP_OLD, STEP7C_LOOP_NEW), (STEP7C_HTML_OLD, STEP7C_HTML_NEW)):
            if t.count(old) != 1:
                sys.exit("the resection loop / report block not found once in ReconstructionEngine_sequentialSfM.cpp (7c)")
            t = t.replace(old, new, 1)
    # 17b (after 0.4.7). 7c applies the parallel resections afterwards, all computed against the scene as it was, so
    #     two views of one rig frame can both come back resected: the first one applied sets the rig pose, and the
    #     second set it again, leaving the first view's observations tested against a pose that was gone. Skip a rig
    #     view whose pose an earlier view of the group defined, as upstream's loop does when it reaches one and as
    #     alicevision/AliceVision#2279 does. Only rig datasets reach it.
    old = ("    auto cheshireApply = [&](int i) {\n"
           "        const IndexT viewId = bestViewIds.at(i);\n"
           "        if (cheshireStatus[i] == 1)\n")
    new = ("    auto cheshireApply = [&](int i) {\n"
           "        const IndexT viewId = bestViewIds.at(i);\n"
           "        // cheshire (step 17b): the parallel resections were computed against the scene as it was, so two views of\n"
           "        // one rig frame can both come back resected. The first one applied sets the rig pose; the next is skipped,\n"
           "        // as upstream skips a view whose rig is already localized (and as alicevision/AliceVision#2279 does).\n"
           "        if (cheshireStatus[i] == 1 && _sfmData.getViews().at(viewId)->isPartOfRig() && _sfmData.isPoseAndIntrinsicDefined(viewId))\n"
           "        {\n"
           "            ALICEVISION_LOG_DEBUG(\"Resection of image \" << i << \" ( view id: \" << viewId\n"
           "                                  << \" ) was skipped: an earlier view of this group localized its rig.\");\n"
           "            cheshireStatus[i] = -1;\n"
           "        }\n"
           "        if (cheshireStatus[i] == 1)\n")
    if "step 17b" not in t:
        if t.count(old) != 1:
            sys.exit("the resection apply step not found once in ReconstructionEngine_sequentialSfM.cpp (17b)")
        t = t.replace(old, new, 1)
    # 17c (after 0.4.7). 7c pushed each view's section of the HTML report under a lock as its resection finished, so
    #     the report's order changed with the threads: the one output of a seeded run that did. Each resection keeps
    #     its section, and the group's sections are pushed in group order once the group is applied, the order of
    #     upstream's loop on one thread (and of alicevision/AliceVision#2279's report). A view 17b skips drops its own:
    #     upstream's loop would not have resected it. The sections themselves are unchanged.
    if "step 17c" not in t:
        for old, new in (
            ("    // cheshire (step 7c): the report is one stream, and this runs on the parallel resections\n"
             "#pragma omp critical(cheshireResectionHtml)\n"
             "    if (!_htmlLogFile.empty())\n"
             "    {\n"
             "        using namespace htmlDocument;\n"
             "        std::ostringstream os;\n"
             "        os << \"Robust resection of view \" << viewId << \": <br>\";\n"
             "        _htmlDocStream->pushInfo(htmlMarkup(\"h4\", os.str()));\n",
             "    // cheshire (step 17c): this runs on the parallel resections, so the view's section of the report is kept with\n"
             "    // its resection and pushed in group order once the group is applied (resection), not as the threads finish\n"
             "    if (!_htmlLogFile.empty())\n"
             "    {\n"
             "        using namespace htmlDocument;\n"
             "        std::ostringstream os;\n"
             "        os << \"Robust resection of view \" << viewId << \": <br>\";\n"
             "        resectionData.cheshireHtml = htmlMarkup(\"h4\", os.str());\n"),
            ("           << \"- % points validated: \" << resectionData.vec_inliers.size() / static_cast<float>(resectionData.featuresId.size()) << \"<br>\";\n"
             "\n"
             "        _htmlDocStream->pushInfo(os.str());\n",
             "           << \"- % points validated: \" << resectionData.vec_inliers.size() / static_cast<float>(resectionData.featuresId.size()) << \"<br>\";\n"
             "\n"
             "        resectionData.cheshireHtml += os.str();\n"),
            ("            cheshireStatus[i] = -1;\n"
             "        }\n"
             "        if (cheshireStatus[i] == 1)\n",
             "            cheshireStatus[i] = -1;\n"
             "            cheshireResections[i].cheshireHtml.clear();  // cheshire (step 17c)\n"
             "        }\n"
             "        if (cheshireStatus[i] == 1)\n"),
            # before 7h, which wraps these loops in its timers and anchors up to the closing brace
            ("    for (int i : cheshireFirstUse)\n"
             "    {\n"
             "        cheshireStatus[i] = cheshireResect(i);\n"
             "        cheshireApply(i);\n"
             "    }\n",
             "    for (int i : cheshireFirstUse)\n"
             "    {\n"
             "        cheshireStatus[i] = cheshireResect(i);\n"
             "        cheshireApply(i);\n"
             "    }\n"
             "    // cheshire (step 17c): the views' sections of the report, in group order, whatever order the threads finished in\n"
             "    if (!_htmlLogFile.empty())\n"
             "        for (const ResectionData& cheshireResection : cheshireResections)\n"
             "            if (!cheshireResection.cheshireHtml.empty())\n"
             "                _htmlDocStream->pushInfo(cheshireResection.cheshireHtml);\n")):
            if t.count(old) != 1:
                sys.exit("a resection report anchor not found once in ReconstructionEngine_sequentialSfM.cpp (17c)")
            t = t.replace(old, new, 1)
    eng7c.write_text(t, encoding="utf-8", newline="")
    t = eh.read_text(encoding="utf-8")
    if "step 17c" not in t:
        old = ("        /// pose estimated by the resection" + NL
               + "        geometry::Pose3 pose;" + NL
               + "    };" + NL)
        if t.count(old) != 1:
            sys.exit("ResectionData's pose member not found once in ReconstructionEngine_sequentialSfM.hpp (17c)")
        t = t.replace(old, "        /// pose estimated by the resection" + NL
                      + "        geometry::Pose3 pose;" + NL
                      + "        /// cheshire (step 17c): the view's section of the HTML report, pushed in group order" + NL
                      + "        std::string cheshireHtml;" + NL
                      + "    };" + NL, 1)
        eh.write_text(t, encoding="utf-8", newline="")

    # 5s. The passes after every bundle-adjustment iteration - the pixel and angle outlier tests
    #     over every observation and the per-pose observation recount - walk the whole scene for a
    #     solve the local strategy mostly did not touch. hip/port/sfm_ba/postAdjust.inc restricts
    #     them, exactly, to the landmarks observed by a refined pose or through a refined intrinsic
    #     (found through the tracks-per-view index) and the poses that lost observations; the
    #     upstream passes run unchanged without the local strategy and after a pose is erased.
    #     OPT-IN, CHESHIRE_SFM_LOCAL_PASSES=1: about 40 s either way at 884 views, the case is
    #     thousands of views (docs/04). CHESHIRE_SFM_PROFILE=1 prints one line per iteration.
    shutil.copy2(ROOT / "hip" / "port" / "sfm_ba" / "postAdjust.inc", AV / "src/aliceVision/sfm/pipeline/sequential/postAdjust.inc")
    t = eng.read_text(encoding="utf-8")
    if "postAdjust.inc" not in t:
        old = "#include <aliceVision/utils/filesIO.hpp>" + NL
        if t.count(old) != 1:
            sys.exit("filesIO include not found once in ReconstructionEngine_sequentialSfM.cpp")
        t = t.replace(old, old + '#include "aliceVision/sfm/pipeline/sequential/postAdjust.inc"  // cheshire: step 5s' + NL, 1)
        old = ("        nbOutliers = removeOutliers();" + NL
               + NL
               + "        std::set<IndexT> removedViewsIdIteration;" + NL
               + "        eraseUnstablePosesAndObservations(this->_sfmData, _params.minPointsPerPose, _params.minTrackLength, &removedViewsIdIteration);" + NL)
        if t.count(old) != 1:
            sys.exit("post-adjust block not found once in ReconstructionEngine_sequentialSfM.cpp")
        t = t.replace(old, r"""        // cheshire (step 5s): the passes after the solve, proportional to what it touched (postAdjust.inc)
        std::set<IndexT> cheshireViewsWithErasures;
        std::size_t cheshireCandidates = 0, cheshirePosesChecked = 0;
        bool cheshireFullPass = true;
        const auto cheshirePostT0 = std::chrono::steady_clock::now();
        const std::size_t cheshireLandmarksBefore = _sfmData.getLandmarks().size();
        nbOutliers = cheshire::removeOutliersAfterAdjust(_sfmData, _map_tracksPerView, _params.featureConstraint, _params.maxReprojectionError,
                                                         _params.minAngleForLandmark, enableLocalStrategy, refineOptions, cheshireViewsWithErasures,
                                                         cheshireCandidates, cheshireFullPass);

        std::set<IndexT> removedViewsIdIteration;
        cheshire::eraseUnstableAfterAdjust(_sfmData, _map_tracksPerView, _params.minPointsPerPose, _params.minTrackLength,
                                           enableLocalStrategy && !cheshireFullPass, cheshireViewsWithErasures, newReconstructedViews,
                                           &removedViewsIdIteration, cheshirePosesChecked);
        if (cheshire::sfmProfileEnabled())
            ALICEVISION_LOG_INFO("cheshire: post-adjust: " << (cheshireFullPass ? "full" : "restricted") << ", candidates " << cheshireCandidates << " of "
                                                           << cheshireLandmarksBefore << " landmarks, poses recounted " << cheshirePosesChecked << ", "
                                                           << std::chrono::duration<double>(std::chrono::steady_clock::now() - cheshirePostT0).count() << " s");
""".replace("\n", NL), 1)
        eng.write_text(t, encoding="utf-8", newline="")

    # 5t. DepthMap: each image decoded once per batch, and only if the device lacks it. The 12-view
    #     chunks of the 884-view set spent 64 of every 78 s per batch decoding EXRs on house-pc
    #     (GPU busy 10 % of the wall): the host image cache holds 16 full-resolution images, a
    #     batch needs ~30, and the prefetch loaded them all - including the ones the device cache
    #     already held from the previous batch - then the upload re-decoded the evicted ones.
    #     hip/port/sgm_fused/prefetch.cpp.txt is the loader; this step adds the two accessors it
    #     needs and upgrades a tree that carries the old block. Results are cache-independent
    #     (maps bit-identical, docs/04).
    ich = AV / "src/aliceVision/mvsUtils/ImagesCache.hpp"
    t = ich.read_text(encoding="utf-8")
    if "getCacheSize" not in t:
        old = "    void setCacheSize(int nbPreload);" + NL
        if t.count(old) != 1:
            sys.exit("setCacheSize declaration not found once in ImagesCache.hpp")
        t = t.replace(old, old + "    int getCacheSize() const { return _N_PRELOADED_IMAGES; }  // cheshire: the loader decodes in groups of this size" + NL, 1)
        ich.write_text(t, encoding="utf-8", newline="")
    dch = AV / "src/aliceVision/depthMap/cuda/host/DeviceCache.hpp"
    t = dch.read_text(encoding="utf-8")
    if "hasMipmapImage" not in t:
        old = "    void addCameraParams(int camId, int downscale, const mvsUtils::MultiViewParams& mp);" + NL
        if t.count(old) != 1:
            sys.exit("addCameraParams declaration not found once in DeviceCache.hpp")
        t = t.replace(old, "    /**" + NL
                           + "     * @brief cheshire: does the current device's mipmap cache hold this camera? No LRU update." + NL
                           + "     */" + NL
                           + "    bool hasMipmapImage(int camId);" + NL + NL + old, 1)
        dch.write_text(t, encoding="utf-8", newline="")
    dcc = AV / "src/aliceVision/depthMap/cuda/host/DeviceCache.cpp"
    t = dcc.read_text(encoding="utf-8")
    if "hasMipmapImage" not in t:
        old = "void DeviceCache::addCameraParams(int camId, int downscale, const mvsUtils::MultiViewParams& mp)" + NL
        if t.count(old) != 1:
            sys.exit("addCameraParams definition not found once in DeviceCache.cpp")
        t = t.replace(old, "bool DeviceCache::hasMipmapImage(int camId)" + NL + "{" + NL
                           + "    // cheshire: a lookup only; LRUCache::getIndex does not touch the recency list" + NL
                           + "    return getCurrentDeviceCache().mipmapCache.getIndex(camId) >= 0;" + NL + "}" + NL + NL + old, 1)
        dcc.write_text(t, encoding="utf-8", newline="")
    dme = AV / "src/aliceVision/depthMap/DepthMapEstimator.cpp"
    t = dme.read_text(encoding="utf-8")
    if "cheshire: depth map batch" not in t:
        i0 = t.find("        // cheshire: prefetch this batch's images in parallel.")
        anchor = "        // load tile R and corresponding T cameras in device cache" + NL
        i1 = t.find(anchor, i0)
        if i0 < 0 or i1 < i0:
            sys.exit("old prefetch block not found in DepthMapEstimator.cpp")
        t = t[:i0] + (ROOT / "hip/port/sgm_fused/prefetch.cpp.txt").read_text(encoding="utf-8").replace("\n", NL) + t[i1:]
    if "#include <chrono>" not in t:
        old = "#include <algorithm>" + NL
        if t.count(old) != 1:
            sys.exit("algorithm include not found once in DepthMapEstimator.cpp")
        t = t.replace(old, old + "#include <chrono>" + NL, 1)
    dme.write_text(t, encoding="utf-8", newline="")

    # 5u. DepthMap: the chunk's cameras in a nearest-neighbour tour over their centres. A 12-view
    #     chunk in index (view-id hash) order was 12 unrelated cameras needing 114 distinct images;
    #     in tour order consecutive R cameras share their T cameras, so the once-per-batch loader
    #     (5t) has something to reuse. Outputs are per view id and unchanged (bit-identical maps).
    #     CHESHIRE_DEPTHMAP_ORDER=0 restores the index order.
    mde = AV / "src/software/pipeline/main_depthMapEstimation.cpp"
    t = mde.read_text(encoding="utf-8")
    if "cheshireCameraOrder" not in t:
        func = (ROOT / "hip/port/sgm_fused/camera_order.cpp.txt").read_text(encoding="utf-8").replace("\n", NL)
        inc = "#include <boost/program_options.hpp>" + NL
        if t.count(inc) != 1:
            sys.exit("program_options include not found once in main_depthMapEstimation.cpp")
        t = t.replace(inc, inc + "#include <cstdlib>" + NL + "#include <numeric>" + NL + "#include <string>" + NL, 1)
        anchor = "int aliceVision_main(int argc, char* argv[])" + NL
        if t.count(anchor) != 1:
            sys.exit("aliceVision_main not found once in main_depthMapEstimation.cpp")
        t = t.replace(anchor, func + anchor, 1)
        old = "    // camera list" + NL + "    std::vector<int> cams;" + NL
        if t.count(old) != 1:
            sys.exit("camera list block not found once in main_depthMapEstimation.cpp")
        t = t.replace(old, "    const std::vector<int> cheshireOrder = cheshireCameraOrder(mp);  // cheshire: tour order" + NL + old, 1)
        old = "        for (int rc = 0; rc < mp.ncams; ++rc)  // process all cameras" + NL + "            cams.push_back(rc);" + NL
        if t.count(old) != 1:
            sys.exit("all-cameras loop not found once in main_depthMapEstimation.cpp")
        t = t.replace(old, "        for (int rc = 0; rc < mp.ncams; ++rc)  // process all cameras" + NL + "            cams.push_back(cheshireOrder[rc]);" + NL, 1)
        old = "        for (int rc = rangeStart; rc < std::min(rangeStart + rangeSize, mp.ncams); ++rc)" + NL + "            cams.push_back(rc);" + NL
        if t.count(old) != 1:
            sys.exit("range loop not found once in main_depthMapEstimation.cpp")
        t = t.replace(old, "        for (int rc = rangeStart; rc < std::min(rangeStart + rangeSize, mp.ncams); ++rc)" + NL + "            cams.push_back(cheshireOrder[rc]);" + NL, 1)
        mde.write_text(t, encoding="utf-8", newline="")

    # 5u (continued). The estimator assumed a batch's cameras are consecutive indices: the batch
    #     slot was tile.rc % nbRcPerBatch and the write loop walked the index range firstRc..lastRc.
    #     Both go by position in the tile list now (hip/port/sgm_fused/batch_by_position.py.txt
    #     holds the two replacements).
    t = dme.read_text(encoding="utf-8")
    if "by position in the batch" not in t:
        rep = (ROOT / "hip/port/sgm_fused/batch_by_position.py.txt").read_text(encoding="utf-8")
        oldSlot, newSlot, oldWrite, newWrite = [x.replace("\n", NL) for x in rep.split("=====\n")]
        if t.count(oldSlot) != 1 or t.count(oldWrite) != 1:
            sys.exit("batch slot / write block not found once in DepthMapEstimator.cpp")
        t = t.replace(oldSlot, newSlot, 1).replace(oldWrite, newWrite, 1)
        dme.write_text(t, encoding="utf-8", newline="")

    # 5v. EXR files read through OpenEXR directly. OpenImageIO's ImageBuf::read of the 73 MB half
    #     RGBA EXRs PrepareDenseScene writes takes 1.8-2.0 s each on the RX 9070 box regardless of
    #     threads; Imf::InputFile with the OpenEXR pool takes 0.3 s, identical values. The depth-map
    #     node decodes ~10 per view, texturing every one per sheet. The reader is its own
    #     translation unit of the image library (main_cameraInit.cpp includes io.cpp directly, so
    #     OpenEXR headers cannot live there); io.cpp calls it for float RGB/RGBA reads in the stored
    #     colour space and keeps OpenImageIO for everything else. CHESHIRE_EXR_DIRECT=0 disables it.
    shutil.copy2(ROOT / "hip" / "port" / "sgm_fused" / "cheshireExr.hpp.txt", AV / "src/aliceVision/image/cheshireExr.hpp")
    shutil.copy2(ROOT / "hip" / "port" / "sgm_fused" / "cheshireExr.cpp.txt", AV / "src/aliceVision/image/cheshireExr.cpp")
    icm = AV / "src/aliceVision/image/CMakeLists.txt"
    t = icm.read_text(encoding="utf-8")
    if "cheshireExr" not in t:
        for old, new in (("    io.hpp" + NL, "    io.hpp" + NL + "    cheshireExr.hpp" + NL), ("    io.cpp" + NL, "    io.cpp" + NL + "    cheshireExr.cpp" + NL)):
            if t.count(old) != 1:
                sys.exit("image/CMakeLists.txt source list anchor not found once")
            t = t.replace(old, new, 1)
        icm.write_text(t, encoding="utf-8", newline="")
    iop = AV / "src/aliceVision/image/io.cpp"
    t = iop.read_text(encoding="utf-8")
    if "cheshireReadExr" not in t:
        inc = "#include <aliceVision/image/io.hpp>" + NL
        if t.count(inc) != 1:
            sys.exit("io.hpp include not found once in image/io.cpp")
        t = t.replace(inc, inc + "#include <aliceVision/image/cheshireExr.hpp>  // cheshire: step 5v" + NL, 1)
        two = "        ALICEVISION_THROW_ERROR(\"Load of 2 channels is not supported. Image file: '\" + path + \"'.\")"
        anchor = two + NL + NL + "    oiio::ImageSpec configSpec;" + NL
        if t.count(anchor) != 1:
            sys.exit("readImage configSpec anchor not found once in image/io.cpp")
        call = (ROOT / "hip/port/sgm_fused/exr_call.cpp.txt").read_text(encoding="utf-8").replace("\n", NL)
        t = t.replace(anchor, two + NL + NL + call + "    oiio::ImageSpec configSpec;" + NL, 1)
        iop.write_text(t, encoding="utf-8", newline="")

    # 5w. OpenImageIO's resize with one thread when called from inside a parallel region. The
    #     depth-map node downscales every image on the host right after reading it (mp process
    #     downscale), inside the prefetch loop: twelve resizes at once, each with OpenImageIO's
    #     twelve workers, took 10 s per batch of 16 images against 0.7 s of decoding; the result
    #     does not depend on the thread count (docs/04, 0.3.4 "the depth-map node was decoding").
    iac = AV / "src/aliceVision/image/imageAlgo.cpp"
    t = iac.read_text(encoding="utf-8")
    if "step 5w" not in t:
        old = "#include <OpenImageIO/imagebufalgo.h>" + NL
        if t.count(old) != 1:
            sys.exit("imagebufalgo include not found once in imageAlgo.cpp")
        t = t.replace(old, old + "#include <aliceVision/alicevision_omp.hpp>  // cheshire: step 5w" + NL
                      + "#if !ALICEVISION_IS_DEFINED(ALICEVISION_HAVE_OPENMP)" + NL + "inline int omp_in_parallel() { return 0; }" + NL + "#endif" + NL, 1)
        old = "    oiio::ImageBufAlgo::resize(outBuf, inBuf, filter, filterSize, oiio::ROI::All());" + NL
        if t.count(old) != 1:
            sys.exit("resize call not found once in imageAlgo.cpp")
        t = t.replace(old, "    // cheshire (step 5w): one thread per call when the caller is already parallel. The depth-map" + NL
                      + "    // node downscales every image it reads, inside its prefetch loop: twelve of these at once," + NL
                      + "    // each handing OpenImageIO twelve workers, took 10 s per batch of 16 images for 0.7 s of" + NL
                      + "    // decoding. The result does not depend on the thread count." + NL
                      + "    oiio::ImageBufAlgo::resize(outBuf, inBuf, filter, filterSize, oiio::ROI::All(), omp_in_parallel() ? 1 : 0);" + NL, 1)
        iac.write_text(t, encoding="utf-8", newline="")

    # 5x. The default downscale computed directly. imageAlgo::resizeImage with an empty filter is
    #     ImageBufAlgo::resize with lanczos3, a 13 x 13 footprint per output pixel for a 2x
    #     downscale, 7.3 s of CPU per 6000x3376 RGBA image - the depth-map node does it for every
    #     image it loads, and it was the node's real cost (docs/04). hip/port/sgm_fused/
    #     cheshireResize.hpp.txt is the same arithmetic in the same order with the taps computed
    #     once per column and row: 0 of 20 million values differ against ImageBufAlgo::resize
    #     itself (build/exrbench/exrresize.cpp), 0.4 s a thread. CHESHIRE_RESIZE_EXACT=0 disables.
    shutil.copy2(ROOT / "hip" / "port" / "sgm_fused" / "cheshireResize.hpp.txt", AV / "src/aliceVision/image/cheshireResize.hpp")
    icm = AV / "src/aliceVision/image/CMakeLists.txt"
    t = icm.read_text(encoding="utf-8")
    if "cheshireResize.hpp" not in t:
        old = "    cheshireExr.hpp" + NL
        if t.count(old) != 1:
            sys.exit("cheshireExr.hpp header entry not found once in image/CMakeLists.txt")
        t = t.replace(old, old + "    cheshireResize.hpp" + NL, 1)
        icm.write_text(t, encoding="utf-8", newline="")
    iac = AV / "src/aliceVision/image/imageAlgo.cpp"
    t = iac.read_text(encoding="utf-8")
    if "step 5x" not in t:
        old = "#include <aliceVision/alicevision_omp.hpp>  // cheshire: step 5w" + NL
        if t.count(old) != 1:
            sys.exit("step 5w include not found once in imageAlgo.cpp")
        t = t.replace(old, old + "#include <aliceVision/image/cheshireResize.hpp>  // cheshire: step 5x" + NL + "#include <cstdlib>" + NL
                      + ("" if "#include <mutex>" in t else "#include <mutex>" + NL + "#include <string>" + NL), 1)
        old = ("    const oiio::ImageBuf inBuf(oiio::ImageSpec(inWidth, inHeight, nchannels, typeDesc), const_cast<T*>(inBuffer));" + NL
               + "    oiio::ImageBuf outBuf(oiio::ImageSpec(outWidth, outHeight, nchannels, typeDesc), outBuffer);" + NL)
        head = "void resizeImage(oiio::TypeDesc typeDesc," + NL
        h0 = t.find(head)
        i0 = t.find(old, h0) if h0 >= 0 else -1
        if h0 < 0 or i0 < 0:  # the same two lines occur in two other functions; take the one in this template
            sys.exit("resizeImage(typeDesc) buffer lines not found in imageAlgo.cpp")
        t = t[:i0] + (ROOT / "hip/port/sgm_fused/resize_call.cpp.txt").read_text(encoding="utf-8").replace("\n", NL) + t[i0 + len(old):]
        iac.write_text(t, encoding="utf-8", newline="")

    # 5y. PrepareDenseScene writes ZIP (16 scanlines per block) instead of the writer's default
    #     ZIPS (one per scanline): the same pixels, fewer zlib streams, a cheaper write and a cheaper
    #     read in every later node (the depth-map node loads each image ~3.5 times over a job).
    #     CHESHIRE_PDS_EXR_COMPRESSION overrides. hip/port/sgm_fused/pds_write_options.cpp.txt is
    #     the helper.
    pds = AV / "src/software/pipeline/main_prepareDenseScene.cpp"
    t = pds.read_text(encoding="utf-8")
    if "cheshirePdsWriteOptions" not in t:
        anchor = "template<class ImageT, class MaskFuncT>" + NL  # the process() template that writes the images
        if t.count(anchor) != 1:
            sys.exit("process template not found once in main_prepareDenseScene.cpp")
        t = t.replace(anchor, (ROOT / "hip/port/sgm_fused/pds_write_options.cpp.txt").read_text(encoding="utf-8").replace("\n", NL) + anchor, 1)
        old = "image::ImageWriteOptions(), metadata);"
        if t.count(old) != 2:
            sys.exit("two writeImage calls expected in main_prepareDenseScene.cpp")
        t = t.replace(old, "cheshirePdsWriteOptions(), metadata);")
        if "#include <cstdlib>" not in t:
            inc = "#include <boost/program_options.hpp>" + NL
            if t.count(inc) != 1:
                sys.exit("program_options include not found once in main_prepareDenseScene.cpp")
            t = t.replace(inc, inc + "#include <cstdlib>" + NL + "#include <string>" + NL, 1)
        pds.write_text(t, encoding="utf-8", newline="")

    # 5z. Meshroom's DepthMap node in blocks of 48 views instead of 12 (the AliceVision-provided
    #     node for Meshroom 2025 pairings; meshroom-overrides/DepthMap.py does the same for 2023.3).
    #     Each chunk is a process that loads the SfM data, probes the device and starts with a cold
    #     image cache - 19-27 s before its first tile at 884 views, 74 times. Same command line,
    #     same UID, so caches stay valid.
    dmn = AV / "meshroom/aliceVision/DepthMap.py"
    t = dmn.read_text(encoding="utf-8")
    if "cheshire" not in t:
        old = "    parallelization = desc.Parallelization(blockSize=12)" + NL
        if t.count(old) != 1:
            sys.exit("DepthMap.py parallelization line not found once")
        t = t.replace(old, "    parallelization = desc.Parallelization(blockSize=48)  # cheshire: 12 upstream; a chunk is a process with a cold cache" + NL, 1)
        dmn.write_text(t, encoding="utf-8", newline="")

    # 5z (continued). The Meshroom node overrides (meshroom-overrides/: DepthMap.py for 2023.3, and
    #     since 0.3.6 DepthMap.2025.py for 2025.1, whose nodes are source in the AliceVision tree) ship
    #     in every package under share/cheshire/meshroom-overrides/, from where the pairing scripts
    #     install the one that fits the Meshroom they pair.
    (AV / "meshroom-overrides").mkdir(exist_ok=True)
    for f in sorted((ROOT / "meshroom-overrides").glob("*.py")):
        shutil.copy2(f, AV / "meshroom-overrides" / f.name)
    top = AV / "CMakeLists.txt"
    t = top.read_text(encoding="utf-8")
    if "meshroom-overrides" not in t:
        anchor = ("if (ALICEVISION_INSTALL_MESHROOM_PLUGIN)" + NL + "    install(" + NL + "        DIRECTORY meshroom" + NL
                  + "        DESTINATION ${CMAKE_INSTALL_DATADIR}" + NL + "    )" + NL + "endif()" + NL)
        if t.count(anchor) != 1:
            sys.exit("meshroom install rule not found once in the top-level CMakeLists.txt")
        rule = (NL + "# cheshire (step 5z): the Meshroom node overrides the pairing scripts install (docs/04)" + NL
                + "install(" + NL + "    DIRECTORY meshroom-overrides" + NL + "    DESTINATION ${CMAKE_INSTALL_DATADIR}/cheshire" + NL + ")" + NL)
        t = t.replace(anchor, anchor + rule, 1)
        top.write_text(t, encoding="utf-8", newline="")

    # 6a. A per-phase profile of mvsUtils::loadImage, CHESHIRE_LOAD_PROFILE=1: the read, the second
    #     open for the exposure metadata, the exposure multiply, the colour conversion and the process
    #     downscale, one line per load. Texturing is load-bound (600-640 s of an 11-12 min pass at 884
    #     views on the RX 9070 box) and the load's parts are unmeasured. The edits are in
    #     hip/port/sgm_fused/load_profile.json (anchor, replacement pairs). No change when unset.
    fio = AV / "src/aliceVision/mvsUtils/fileIO.cpp"
    t = fio.read_text(encoding="utf-8")
    if "cheshireLoadProfileOn" not in t:
        import json as _json
        for old, new in _json.loads((ROOT / "hip/port/sgm_fused/load_profile.json").read_text(encoding="utf-8")):
            o, n = old.replace("\n", NL), new.replace("\n", NL)
            if t.count(o) != 1:
                sys.exit("loadImage profile anchor not found once in fileIO.cpp: " + old[:60])
            t = t.replace(o, n, 1)
        fio.write_text(t, encoding="utf-8", newline="")

    # 6b. RelativePoseKernel_K, the essential-matrix sibling of 4x: its error() rebuilds F from E
    #     for every correspondence. errors() now builds F once per model and applies the same
    #     per-point error, so the residuals are unchanged. SfM's initial pair and the E filter.
    rp = AV / "src/aliceVision/multiview/RelativePoseKernel.hpp"
    t = rp.read_text(encoding="utf-8")
    if "cheshire (step 6b)" not in t:
        old = (ROOT / "hip/port/sgm_fused/f_once_anchor.txt").read_text(encoding="utf-8").replace("\n", NL)
        if t.count(old) != 1:
            sys.exit("RelativePoseKernel_K::error not found once in RelativePoseKernel.hpp")
        t = t.replace(old, old + (ROOT / "hip/port/sgm_fused/f_once_errors.txt").read_text(encoding="utf-8").replace("\n", NL), 1)
        rp.write_text(t, encoding="utf-8", newline="")

    # 6c. The image cache's read-ahead threads decode on their own thread. Texturing reads 4 cameras
    #     ahead through std::async and each read went through OpenEXR's one shared pool, which
    #     serialises concurrent files (the 5v finding). cheshireExr.hpp's ConcurrentLoadScope, set by
    #     the async task, makes the direct reader decode inline as it does inside an OpenMP loop.
    icc = AV / "src/aliceVision/mvsUtils/ImagesCache.cpp"
    t = icc.read_text(encoding="utf-8")
    if "cheshire (step 6c)" not in t:
        old, new = [x.replace("\n", NL) for x in (ROOT / "hip/port/sgm_fused/imagescache_async.txt").read_text(encoding="utf-8").split("=====\n")]
        if t.count(old) != 1:
            sys.exit("refreshImage_async not found once in ImagesCache.cpp")
        t = t.replace(old, new, 1)
        inc = "#include <aliceVision/mvsUtils/fileIO.hpp>" + NL
        if t.count(inc) != 1:
            sys.exit("fileIO.hpp include not found once in ImagesCache.cpp")
        t = t.replace(inc, inc + "#include <aliceVision/image/cheshireExr.hpp>  // cheshire: step 6c" + NL, 1)
        icc.write_text(t, encoding="utf-8", newline="")
    # the reader's own files are copied fresh by step 5v on every run

    # 6d. The depth-map node's process downscale on the device (HIP builds). The host lanczos3
    #     downscale after every read was 55 % of a depth-map load's CPU (5x made it exact and 18x
    #     cheaper, it is still the larger half of a load on the i3). The image cache keeps full-
    #     resolution floats (CheshireFullResolutionScope in fileIO), DeviceCache::addMipmapImage
    #     uploads them, imageProcessing/cheshireDownscale.cu applies the host's tap tables in the host's
    #     order with contraction off and the same half(value * 255) conversion, and the mipmap is filled
    #     from the device buffer. Same bytes. CHESHIRE_DEPTHMAP_DEVICE_DOWNSCALE=0 keeps the host path.
    #     The edits are (file, anchor, replacement) triples in hip/port/sgm_fused/device_downscale.json.
    cu_dir = AV / "src/aliceVision/depthMap/cuda/imageProcessing"
    shutil.copy2(ROOT / "hip/port/sgm_fused/cheshireDownscale.cu.txt", cu_dir / "cheshireDownscale.cu")
    shutil.copy2(ROOT / "hip/port/sgm_fused/cheshireDownscale.hpp.txt", cu_dir / "cheshireDownscale.hpp")
    import json as _json
    for rel, old, new in _json.loads((ROOT / "hip/port/sgm_fused/device_downscale.json").read_text(encoding="utf-8")):
        f = AV / rel
        t = f.read_text(encoding="utf-8")
        o, n = old.replace("\n", NL), new.replace("\n", NL)
        if n in t:
            continue
        if t.count(o) != 1:
            sys.exit("step 6d anchor not found once in " + rel + ": " + old[:60])
        t = t.replace(o, n, 1)
        f.write_text(t, encoding="utf-8", newline="")

    # 6e. Texturing reads ahead on every hardware thread but one (within the image cache's slots).
    #     After 6c each read-ahead thread decodes on its own thread; four of them kept a 12-thread box
    #     waiting 0.25 s per camera, and a host whose available RAM missed the 4 GB margin (house-pc)
    #     read one camera ahead with 20 cache slots already allocated. Concurrency only.
    tx = AV / "src/aliceVision/mesh/Texturing.cpp"
    t = tx.read_text(encoding="utf-8")
    if "cheshire (step 6e)" not in t:
        anchor = '    ALICEVISION_LOG_INFO("Total amount of available RAM: " << availableRam << " MB.");' + NL
        if t.count(anchor) != 1:
            sys.exit("texturing RAM log line not found once in Texturing.cpp")
        t = t.replace(anchor, anchor + (ROOT / "hip/port/gpu_texturing/readahead.cpp.txt").read_text(encoding="utf-8").replace("\n", NL), 1)
        inc = "#include <cstdlib>  // cheshire" + NL
        if t.count(inc) != 1:
            sys.exit("cheshire cstdlib include not found once in Texturing.cpp")
        t = t.replace(inc, inc + "#include <thread>  // cheshire (step 6e)" + NL, 1)
        tx.write_text(t, encoding="utf-8", newline="")

    # 6f. PrepareDenseScene writes ZIP at level 1 (method:level in CHESHIRE_PDS_EXR_COMPRESSION):
    #     a third less write time than OpenEXR's default level 4 for a 1.7 % larger file and the same
    #     pixels. 5y inserts the new helper in a fresh tree; this upgrades a tree that has the old one.
    pds = AV / "src/software/pipeline/main_prepareDenseScene.cpp"
    t = pds.read_text(encoding="utf-8")
    if "step 6f" not in t:
        old, new = [x.replace("\n", NL) for x in (ROOT / "hip/port/sgm_fused/pds_level_upgrade.txt").read_text(encoding="utf-8").split("=====\n")]
        if t.count(old) != 1:
            sys.exit("the 5y write-options helper not found once in main_prepareDenseScene.cpp")
        t = t.replace(old, new, 1)
        t = t.replace("(CHESHIRE_PDS_EXR_COMPRESSION to change; upstream's default is zips)",
                      "(CHESHIRE_PDS_EXR_COMPRESSION=method[:level] to change; upstream's default is zips at level 4)")
        pds.write_text(t, encoding="utf-8", newline="")

    # 6g. Fusion's max observation angle per point over unordered camera pairs, each camera's
    #     direction normalised once: the angle is symmetric bit for bit and never NaN, and the
    #     directions and angles are upstream's expressions, so the maximum is unchanged with half
    #     the acos calls and k normalisations instead of 2k(k-1) (48 s of the 884-view Meshing on
    #     house-pc).
    pcf = AV / "src/aliceVision/fuseCut/PointCloud.cpp"
    t = pcf.read_text(encoding="utf-8")
    if "cheshire (step 6g)" not in t:
        old, new = [x.replace("\n", NL) for x in (ROOT / "hip/port/fusion_filter/angle_pairs.txt").read_text(encoding="utf-8").split("=====\n")]
        if t.count(old) != 1:
            sys.exit("max-angle loop not found once in fuseCut/PointCloud.cpp")
        pcf.write_text(t.replace(old, new, 1), encoding="utf-8", newline="")

    # 6j. removeInvalidPoints (the variant with the vertex attributes) moves each surviving vertex's
    #     camera list into the new array instead of copying it: the same contents, without a heap
    #     allocation and a free per vertex (about ten million at 884 views, five calls per Meshing).
    t = pcf.read_text(encoding="utf-8")
    if "cheshire (step 6j)" not in t:
        old, new = [x.replace("\n", NL) for x in (ROOT / "hip/port/fusion_filter/remove_invalid_moves.txt").read_text(encoding="utf-8").split("=====\n")]
        if t.count(old) != 1:
            sys.exit("step 6j: the attribute copy not found once in fuseCut/PointCloud.cpp")
        pcf.write_text(t.replace(old, new, 1), encoding="utf-8", newline="")

    # 6h. binarize's facet weights once per interior facet (hip/port/meshing_csr/facet_pairs.txt):
    #     both weights of a facet need the same two circumsphere centres and the mirror's entry is
    #     the same values swapped, so each centre is computed once per cell and each interior facet
    #     once (16 centres per cell to about 3; 33 s on house-pc's i3 at 884 views). Exact:
    #     CHESHIRE_GPU_VOTE_LOG=1 compares every entry with upstream's per-facet computation.
    t = gfp.read_text(encoding="utf-8")
    if "cheshire (step 6h)" not in t:
        old_loop, new_loop, anchor, helper, inc_old, inc_new = [
            x.replace("\n", NL) for x in (ROOT / "hip/port/meshing_csr/facet_pairs.txt").read_text(encoding="utf-8").split("=====\n")]
        for what, text in (("facet-weight loop", old_loop), ("binarizeImpl", anchor), ("<cmath> include", inc_old)):
            if t.count(text) != 1:
                sys.exit("step 6h: %s not found once in fuseCut/GraphFiller.cpp" % what)
        t = t.replace(old_loop, new_loop, 1).replace(anchor, helper + anchor, 1).replace(inc_old, inc_new, 1)
        gfp.write_text(t, encoding="utf-8", newline="")

    # 6i. MeshClean's passes with a parallel read-only pre-screen (hip/port/meshing_cpu/
    #     meshclean_prescreen.txt): path::isWrongPt on every candidate in parallel, upstream's
    #     deployAll in parallel on those that do not split (they write only their own entries), then
    #     upstream's deployAll in index order on the splitting points and on every point an earlier
    #     split of the pass touched; after the first pass the candidates are the points a split
    #     touched. And the arrays a split appends to grow by an eighth instead of a fixed step (the
    #     first pass copied the 24-million-entry edge array every few hundred splits). 56 s of the
    #     884-view Meshing on house-pc. CHESHIRE_MESHCLEAN_CHECK=1 compares every structure with
    #     upstream's passes from the same state.
    mcf = AV / "src/aliceVision/mesh/MeshClean.cpp"
    t = mcf.read_text(encoding="utf-8")
    if "cheshire (step 6i)" not in t:
        parts = [x.replace("\n", NL) for x in (ROOT / "hip/port/meshing_cpu/meshclean_prescreen.txt").read_text(encoding="utf-8").split("=====\n")]
        for old, new in zip(parts[0::2], parts[1::2]):
            if t.count(old) != 1:
                sys.exit("step 6i: anchor not found once in mesh/MeshClean.cpp: " + old.splitlines()[0])
            t = t.replace(old, new, 1)
        t, n = re.subn(r"meshClean->(\w+)\.reserveAddIfNeeded\(", r"cheshireReserveAddIfNeeded(meshClean->\1, ", t)
        if n != 9:
            sys.exit("step 6i: expected 9 growth calls in mesh/MeshClean.cpp, found %d" % n)
        mcf.write_text(t, encoding="utf-8", newline="")

    # 6l. MeshClean::init's per-point triangle lists and edge index built by counting
    #     (hip/port/meshing_cpu/meshclean_setup.txt): upstream's two qsorts over 3 entries per
    #     triangle produce lexicographic order, which counting by point and sorting each small bucket
    #     reproduces exactly (10.5 s of the 884-view cleaning locally). CHESHIRE_MESHCLEAN_CHECK=1
    #     runs upstream's setup too and compares.
    t = mcf.read_text(encoding="utf-8")
    if "cheshire (step 6l)" not in t:
        old, new = [x.replace("\n", NL) for x in (ROOT / "hip/port/meshing_cpu/meshclean_setup.txt").read_text(encoding="utf-8").split("=====\n")]
        if t.count(old) != 1:
            sys.exit("step 6l: MeshClean::init not found once in mesh/MeshClean.cpp")
        mcf.write_text(t.replace(old, new, 1), encoding="utf-8", newline="")
    # A tree patched before 2026-09-25 has the edge-bucket sort's comparator as a lambda inside the
    # parallel for, which MSVC's OpenMP rejects (C3014, the Windows CUDA build): name it outside.
    t = mcf.read_text(encoding="utf-8")
    lam_old = (NL.join([
        "#pragma omp parallel for schedule(dynamic, 65536)",
        "        for (int p = 0; p < nPts; ++p)",
        "            if (start[p + 1] - start[p] > 1)",
        "                std::sort(&edgesNeigTris[start[p]], &edgesNeigTris[start[p]] + (start[p + 1] - start[p]),",
        "                          [](const Voxel& u, const Voxel& v) { return u.y < v.y || (u.y == v.y && u.z < v.z); });",
        ""]))
    if lam_old in t:
        # the named-comparator form, taken from meshclean_setup.txt so the two cannot drift
        lam_new = (ROOT / "hip/port/meshing_cpu/meshclean_setup.txt").read_text(encoding="utf-8").split("=====\n")[1]
        a = lam_new.index("        // the comparator is named outside the loop")
        end = "(start[p + 1] - start[p]), byYZ);\n        }\n"
        b = lam_new.index(end, a) + len(end)
        mcf.write_text(t.replace(lam_old, lam_new[a:b].replace("\n", NL), 1), encoding="utf-8", newline="")

    # 6m. The depth-map node's EXRs decoded on the device (HIP builds, CHESHIRE_DEPTHMAP_GPU_EXR=1).
    #     After 6d a load is: OpenEXR inflates the file on the CPU, the image cache holds 324 MB of
    #     floats, DeviceCache uploads them, the device downscales. CheshireEXR (hip/port/cheshireexr,
    #     bit-identical to OpenEXR) takes the file's bytes to the device instead, inflates and converts
    #     there, and 6d's kernel downscales its output on the decoder's stream
    #     (imageProcessing/cheshireDeviceExr.cu); DeviceCache::addMipmapImageFromDevice fills the
    #     mipmap from that. Same texels; files outside the direct reader's scope, a VRAM budget too
    #     small for a decoder, and decode errors all fall back to the host path. The decoder is copied
    #     under depthMap/cuda/hip/cheshireexr/ and compiled in the unity TU. Off by default until its
    #     gate passes on a card. Edits: hip/port/sgm_fused/device_exr.json, as for 6d.
    exr_dst = AV / "src/aliceVision/depthMap/cuda/hip/cheshireexr"
    exr_dst.mkdir(parents=True, exist_ok=True)
    for src in sorted((ROOT / "hip/port/cheshireexr").iterdir()):
        if src.suffix in (".hpp", ".cpp", ".cu", ".md"):
            shutil.copy2(src, exr_dst / src.name)
    for f in ["asyncBackend.hpp", "cudaRuntime.cuh"]:
        shutil.copy2(ROOT / "hip/port/cheshiregpu" / f, exr_dst / f)
    shutil.copy2(ROOT / "hip/port/sgm_fused/cheshireDeviceExr.cu.txt", cu_dir / "cheshireDeviceExr.cu")
    shutil.copy2(ROOT / "hip/port/sgm_fused/cheshireDeviceExr.hpp.txt", cu_dir / "cheshireDeviceExr.hpp")
    for rel, old, new in _json.loads((ROOT / "hip/port/sgm_fused/device_exr.json").read_text(encoding="utf-8")):
        f = AV / rel
        t = f.read_text(encoding="utf-8")
        o, n = old.replace("\n", NL), new.replace("\n", NL)
        if n in t:
            continue
        if t.count(o) != 1:
            sys.exit("step 6m anchor not found once in " + rel + ": " + old[:60])
        t = t.replace(o, n, 1)
        f.write_text(t, encoding="utf-8", newline="")

    # 6n. An 8-bit RGB JPEG or PNG read as float RGB/RGBA without OpenImageIO's full-image passes
    #     (hip/port/image_read/direct8.txt). PrepareDenseScene's read of a 12 MP photo is 556 ms on
    #     one thread, of which the JPEG decode is 60: the colour conversion is 267 (48 %) and the
    #     channels pass that adds alpha 152 (27 %), both copying the whole image around the 102 ms
    #     the OCIO processor itself takes. The direct path fills the same per-row RGBA scratch line
    #     colorconvert builds and applies the same processor to it; 8 of 8 photos byte-identical in
    #     hip/tests/pdsread/pdsreadbench.cpp. The ColorConfig is kept for the process instead of one
    #     per read. CHESHIRE_READ_DIRECT=0 disables it, CHESHIRE_READ_DIRECT_CHECK=1 compares.
    iop = AV / "src/aliceVision/image/io.cpp"
    t = iop.read_text(encoding="utf-8")
    if "cheshire (step 6n)" not in t:
        helper, call = [x.replace("\n", NL) for x in (ROOT / "hip/port/image_read/direct8.txt").read_text(encoding="utf-8").split("=====\n")]
        inc = "#include <OpenImageIO/imagecache.h>" + NL
        if t.count(inc) != 1:
            sys.exit("step 6n: imagecache include not found once in image/io.cpp")
        t = t.replace(inc, inc + "#include <OpenImageIO/parallel.h>  // cheshire: step 6n" + NL
                      + "#include <aliceVision/alicevision_omp.hpp>" + NL
                      + "#if !ALICEVISION_IS_DEFINED(ALICEVISION_HAVE_OPENMP)" + NL + "inline int omp_in_parallel() { return 0; }" + NL + "#endif" + NL
                      + "#include <array>" + NL + "#include <atomic>" + NL + "#include <cstdio>" + NL + "#include <cstdlib>" + NL
                      + "#include <map>" + NL + "#include <memory>" + NL + "#include <mutex>" + NL + "#include <vector>" + NL, 1)
        sig = ("template<typename T>" + NL + "void readImage(const std::string& path, oiio::TypeDesc format, int nchannels, Image<T>& image, "
               "const ImageReadOptions& imageReadOptions)" + NL)
        if t.count(sig) != 1:
            sys.exit("step 6n: readImage definition not found once in image/io.cpp")
        t = t.replace(sig, helper + sig, 1)
        anchor = "    oiio::ImageSpec configSpec;" + NL + NL + "    const bool isRawImage = isRawFormat(path);" + NL
        if t.count(anchor) != 1:
            sys.exit("step 6n: readImage configSpec anchor not found once in image/io.cpp")
        t = t.replace(anchor, call + anchor, 1)
        iop.write_text(t, encoding="utf-8", newline="")

    # 6o. A lone read-ahead decodes through the pool again. Step 6c made every image-cache read-ahead
    #     decode on its own thread, which pays off when several run at once (the 12-thread box reads 11
    #     cameras ahead after 6e). On a host with RAM for only two cache slots texturing reads one camera
    #     ahead, and 6c left that single read on one thread: house-pc's 884-view texturing went from
    #     14.7 to 32 minutes per atlas pass between s7 and s9. Now a read-ahead that starts while another
    #     is loading decodes inline, a lone one keeps the pool (hip/port/sgm_fused/imagescache_async_lone.txt).
    #     Concurrency only. 6e's comment claimed the default cache has about 20 slots; texturing sets 2.
    icc = AV / "src/aliceVision/mvsUtils/ImagesCache.cpp"
    t = icc.read_text(encoding="utf-8")
    if "step 6o" not in t:
        old, new = [x.replace("\n", NL) for x in (ROOT / "hip/port/sgm_fused/imagescache_async_lone.txt").read_text(encoding="utf-8").split("=====\n")]
        if t.count(old) != 1:
            sys.exit("step 6o: step 6c's refreshImage_async not found once in ImagesCache.cpp")
        t = t.replace(old, new, 1)
        inc = "#include <aliceVision/image/cheshireExr.hpp>  // cheshire: step 6c" + NL
        if t.count(inc) != 1:
            sys.exit("step 6o: the step 6c include not found once in ImagesCache.cpp")
        t = t.replace(inc, inc + "#include <atomic>  // cheshire: step 6o" + NL + "#include <optional>" + NL, 1)
        icc.write_text(t, encoding="utf-8", newline="")
    tx = AV / "src/aliceVision/mesh/Texturing.cpp"
    t = tx.read_text(encoding="utf-8")
    old6e = ("    // image cache's slots (grown to depth + 1 when RAM allows; the default cache already has about 20" + NL
             + "    // slots at 6000x3376, so on a small host the deeper read-ahead costs no memory). Before, a host" + NL)
    new6e = ("    // image cache's slots (grown to depth + 1 when RAM allows; texturing starts the cache at 2 slots, so a" + NL
             + "    // host short of RAM stays one camera ahead, and step 6o gives that lone read the pool). Before, a host" + NL)
    if old6e in t:
        tx.write_text(t.replace(old6e, new6e, 1), encoding="utf-8", newline="")
    elif new6e not in t:
        sys.exit("step 6o: step 6e's comment not found in Texturing.cpp")

    # 6p. The max-flow check judges cut values, not cell labels (hip/port/meshing_csr/maxflow_cut_check.txt).
    #     A minimum cut need not be unique: on the 41-view fold-in graph (11.8 M cells) the GPU and
    #     Boykov-Kolmogorov labellings differed in 2 cells that Boykov-Kolmogorov left undetermined,
    #     and hip/tests/maxflow_test gave both cuts the value 218,448,238.9 in double. CHESHIRE_MAXFLOW_CHECK
    #     now also evaluates both labellings on the adjacency-list graph and reports whether the values
    #     are equal; the cell count stays in the line for information.
    parts = [x.replace("\n", NL) for x in (ROOT / "hip/port/meshing_csr/maxflow_cut_check.txt").read_text(encoding="utf-8").split("=====\n")]
    edits = [("src/aliceVision/fuseCut/MaxFlow_AdjList.hpp", parts[0], parts[1]),
             ("src/aliceVision/fuseCut/GraphFiller.hpp", parts[2], parts[3]),
             ("src/aliceVision/fuseCut/GraphFiller.cpp", parts[4], parts[5]),
             ("src/aliceVision/fuseCut/GraphFiller.cpp", parts[6], parts[7]),
             ("src/aliceVision/fuseCut/GraphFiller.cpp", parts[8], parts[9])]
    for rel, old, new in edits:
        f = AV / rel
        t = f.read_text(encoding="utf-8")
        if new in t:
            continue
        if t.count(old) != 1:
            sys.exit("step 6p anchor not found once in " + rel + ": " + old.strip().splitlines()[0][:70])
        f.write_text(t.replace(old, new, 1), encoding="utf-8", newline="")
    gfc = AV / "src/aliceVision/fuseCut/GraphFiller.cpp"
    t = gfc.read_text(encoding="utf-8")
    if "<iomanip>  // cheshire (step 6p)" not in t:
        inc = "#include <cmath>" + NL
        if t.count(inc) != 1:
            sys.exit("step 6p: cmath include not found once in GraphFiller.cpp")
        gfc.write_text(t.replace(inc, inc + "#include <iomanip>  // cheshire (step 6p)" + NL + "#include <type_traits>" + NL + "#include <algorithm>" + NL, 1), encoding="utf-8", newline="")

    # 5b. Let the CUDA architecture list be chosen. Upstream FORCEs "all-major", which on CUDA 12.9
    #     means real code for sm_50/60/70/80/90 plus PTX - five device compilations of every .cu
    #     when the cards in front of us are both compute 6.1. FORCE beats -D on the command line, so
    #     this has to be patched rather than passed. Upstream's default is kept when the variable is
    #     unset, so the HIP build and anyone building for a spread of cards is unaffected.
    av = AV / "src/CMakeLists.txt"
    t = av.read_text(encoding="utf-8")
    if "CHESHIRE_CUDA_ARCHS" not in t:
        nl_av = "\r\n" if "\r\n" in t else "\n"
        old = ('    set(CMAKE_CUDA_ARCHITECTURES' + nl_av
               + '        "all-major"' + nl_av
               + '        CACHE STRING "CUDA architectures used to build AliceVision" FORCE' + nl_av
               + '    )' + nl_av)
        if t.count(old) != 1:
            sys.exit("CMAKE_CUDA_ARCHITECTURES block not found once in src/CMakeLists.txt")
        new = ('    # cheshire: CHESHIRE_CUDA_ARCHS overrides the architecture list (e.g. 61 for' + nl_av
               + '    # Pascal). Upstream FORCEs all-major, so -D on the command line cannot win.' + nl_av
               + '    if (DEFINED ENV{CHESHIRE_CUDA_ARCHS})' + nl_av
               + '        set(CMAKE_CUDA_ARCHITECTURES' + nl_av
               + '            "$ENV{CHESHIRE_CUDA_ARCHS}"' + nl_av
               + '            CACHE STRING "CUDA architectures used to build AliceVision" FORCE' + nl_av
               + '        )' + nl_av
               + '    else()' + nl_av
               + old.rstrip(nl_av) + nl_av
               + '    endif()' + nl_av)
        t = t.replace(old, new, 1)
        av.write_text(t, encoding="utf-8", newline="")

    # 6r. CheshireJPG in the direct read (docs/notes/cheshirejpg-reads-plan.md). The codec is built from
    #     the Cheshire checkout into the image library with the build's own GPU language and
    #     architectures (CMAKE_HIP_ARCHITECTURES / CMAKE_CUDA_ARCHITECTURES are the build's), linked
    #     PRIVATE, and CHESHIRE_HAVE_JPG turns on its use in 6n's helper (hip/port/image_read/direct8.txt),
    #     where CHESHIRE_GPU_JPEG=1 swaps libjpeg-turbo's decode for the device's (identical pixels).
    #     The API crosses as std::vector<uint8_t>, so the Eigen AVX2/HIP allocation trap does not
    #     apply. aliceVision_image then carries device code, so it is one of build_targets.py's
    #     per-target libraries.
    icm = AV / "src/aliceVision/image/CMakeLists.txt"
    t = icm.read_text(encoding="utf-8")
    if "cheshire (step 6r)" not in t:
        nl_i = "\r\n" if "\r\n" in t else "\n"
        anchor = "alicevision_add_library(aliceVision_image" + nl_i
        if t.count(anchor) != 1:
            sys.exit("step 6r: alicevision_add_library(aliceVision_image not found once in image/CMakeLists.txt")
        block = nl_i.join([
            "# cheshire (step 6r): CheshireJPG (hip/port/cheshirejpg, docs/19) for the direct read's device JPEG",
            "# decode, built from the Cheshire checkout with the build's GPU language and architectures",
            'set(CHESHIRE_JPG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../hip/port/cheshirejpg")',
            'set(CHESHIRE_JPG_LINK "")',
            'if (ALICEVISION_HAVE_CUDA AND EXISTS "${CHESHIRE_JPG_DIR}/CMakeLists.txt")',
            "    if (ALICEVISION_HAVE_HIP)",
            '        set(CHESHIREJPG_GPU HIP CACHE STRING "HIP or CUDA" FORCE)',
            "    else()",
            '        set(CHESHIREJPG_GPU CUDA CACHE STRING "HIP or CUDA" FORCE)',
            "    endif()",
            '    set(CHESHIREJPG_BUILD_TOOL OFF CACHE BOOL "the cheshirejpg command-line tool" FORCE)',
            '    add_subdirectory("${CHESHIRE_JPG_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/cheshirejpg")',
            "    set(CHESHIRE_JPG_LINK CheshireJPG)",
            "endif()", "", ""])
        t = t.replace(anchor, block + anchor, 1)
        priv = "        OpenEXR::OpenEXR" + nl_i + ")" + nl_i
        if t.count(priv) != 1:
            sys.exit("step 6r: the image library's PRIVATE_LINKS end not found once in image/CMakeLists.txt")
        t = t.replace(priv, "        OpenEXR::OpenEXR" + nl_i + "        ${CHESHIRE_JPG_LINK}" + nl_i + ")" + nl_i
                      + "if (CHESHIRE_JPG_LINK)" + nl_i + "    target_compile_definitions(aliceVision_image PRIVATE CHESHIRE_HAVE_JPG=1)" + nl_i
                      + "endif()" + nl_i, 1)
        icm.write_text(t, encoding="utf-8", newline="")
    t = iop.read_text(encoding="utf-8")
    if "cheshire: step 6r" not in t:
        inc = "#include <OpenImageIO/parallel.h>  // cheshire: step 6n" + NL
        if t.count(inc) != 1:
            sys.exit("step 6r: step 6n's include not found once in image/io.cpp")
        t = t.replace(inc, inc + "#if defined(CHESHIRE_HAVE_JPG)  // cheshire: step 6r" + NL + "#include <jpegCodec.hpp>" + NL + "#endif" + NL
                      + "#include <algorithm>" + NL + "#include <condition_variable>" + NL + "#include <fstream>" + NL, 1)
        iop.write_text(t, encoding="utf-8", newline="")

    # 6u. Meshing's dense point cloud SfMData built on every core (hip/port/meshing_cpu/dense_sfm.txt).
    #     main_meshing's createDenseSfMData copied the whole input SfMData, landmarks included, only to
    #     clear them, then built and inserted one landmark per mesh vertex (a projection with
    #     distortion per camera that sees it) on one thread: 13-15 s at 884 views. The input's
    #     landmarks are now set aside for the copy and the landmarks built in parallel, then moved into
    #     the std::map in index order, so the content is upstream's. CHESHIRE_DENSE_SFM=0 keeps
    #     upstream's; CHESHIRE_DENSE_SFM_CHECK=1 compares every landmark and observation in-process.
    mm = AV / "src/software/pipeline/main_meshing.cpp"
    t = mm.read_text(encoding="utf-8")
    if "cheshire (step 6u)" not in t:
        old, new = [x.replace("\n", NL) for x in (ROOT / "hip/port/meshing_cpu/dense_sfm.txt").read_text(encoding="utf-8").split("=====\n")]
        if t.count(old) != 1:
            sys.exit("step 6u: createDenseSfMData not found once in main_meshing.cpp")
        t = t.replace(old, new, 1)
        inc = "#include <cmath>" + NL
        if t.count(inc) != 1:
            sys.exit("step 6u: <cmath> include not found once in main_meshing.cpp")
        t = t.replace(inc, inc + "#include <aliceVision/alicevision_omp.hpp>  // cheshire: step 6u" + NL + "#include <chrono>" + NL
                      + "#include <cstring>" + NL + "#include <vector>" + NL, 1)
        mm.write_text(t, encoding="utf-8", newline="")

    # 6v. The direct EXR reader (5v) inflates ZIP and ZIPS chunks with libdeflate where OpenEXR itself
    #     uses zlib (before 3.2: the Linux bundle's 3.1), hip/port/sgm_fused/cheshireExr.cpp.txt. Same
    #     pixels (decompression has one answer; CHESHIRE_EXR_DEFLATE_CHECK=1 compares every file with
    #     readPixels); the files Cheshire writes are untouched. libdeflate comes from the system (Ubuntu's
    #     libdeflate-dev, already in the bundle through libtiff) or vcpkg (deflate.dll, which OpenEXR 3.4
    #     already loads); without it the reader stays on OpenEXR.
    icm = AV / "src/aliceVision/image/CMakeLists.txt"
    t = icm.read_text(encoding="utf-8")
    if "cheshire (step 6v)" not in t:
        nl_i = "\r\n" if "\r\n" in t else "\n"
        anchor6r = "    target_compile_definitions(aliceVision_image PRIVATE CHESHIRE_HAVE_JPG=1)" + nl_i + "endif()" + nl_i
        if t.count(anchor6r) != 1:
            sys.exit("step 6v: step 6r's CheshireJPG block not found once in image/CMakeLists.txt")
        block = nl_i.join([
            "# cheshire (step 6v): libdeflate for the direct EXR reader's ZIP/ZIPS chunks",
            "find_path(CHESHIRE_DEFLATE_INCLUDE_DIR libdeflate.h)",
            "find_library(CHESHIRE_DEFLATE_LIBRARY NAMES deflate libdeflate)",
            "if (CHESHIRE_DEFLATE_INCLUDE_DIR AND CHESHIRE_DEFLATE_LIBRARY)",
            "    target_include_directories(aliceVision_image PRIVATE ${CHESHIRE_DEFLATE_INCLUDE_DIR})",
            "    target_link_libraries(aliceVision_image PRIVATE ${CHESHIRE_DEFLATE_LIBRARY})",
            "    target_compile_definitions(aliceVision_image PRIVATE CHESHIRE_HAVE_DEFLATE=1)",
            '    message(STATUS "cheshire: libdeflate for the EXR reader: ${CHESHIRE_DEFLATE_LIBRARY}")',
            "else()",
            '    message(STATUS "cheshire: libdeflate not found; the EXR reader inflates through OpenEXR")',
            "endif()", ""])
        t = t.replace(anchor6r, anchor6r + block, 1)
        icm.write_text(t, encoding="utf-8", newline="")

    # 6w. GPS-radius image pairing, opt-in (hip/port/image_matching/gps_pairs.txt): with
    #     CHESHIRE_GPS_PAIRING_RADIUS=<metres>, aliceVision_imageMatching pairs every two views that
    #     carry GPS within that distance, instead of the vocabulary tree's choice between them; views
    #     without GPS keep the method's pairs. On a 444-photo drone survey the tree's partners were a
    #     median 214 m apart and SfM placed 49 photos (docs/04). CHESHIRE_GPS_PAIRING_UNION=1 keeps the
    #     method's pairs too.
    imm = AV / "src/software/pipeline/main_imageMatching.cpp"
    t = imm.read_text(encoding="utf-8")
    if "cheshire (step 6w)" not in t:
        parts = [x.replace("\n", NL) for x in (ROOT / "hip/port/image_matching/gps_pairs.txt").read_text(encoding="utf-8").split("=====\n")]
        if len(parts) != 4:
            sys.exit("step 6w: gps_pairs.txt must hold two old/new pairs")
        for old, new in ((parts[0], parts[1]), (parts[2], parts[3])):
            if t.count(old) != 1:
                sys.exit("step 6w: anchor not found once in main_imageMatching.cpp: " + old[:50])
            t = t.replace(old, new, 1)
        inc = "#include <chrono>" + NL
        if t.count(inc) != 1:
            sys.exit("step 6w: <chrono> include not found once in main_imageMatching.cpp")
        t = t.replace(inc, inc + "#include <algorithm>  // cheshire: step 6w" + NL + "#include <cmath>" + NL + "#include <vector>" + NL, 1)
        desc = 'CmdLine cmdline("The objective of this software is to find images'
        if t.count(desc) != 1:
            sys.exit("step 6w: imageMatching description not found once")
        t = t.replace(desc, 'CmdLine cmdline("(cheshire: CHESHIRE_GPS_PAIRING_RADIUS=<metres> pairs the views that carry GPS by their distance.) '
                            'The objective of this software is to find images', 1)
        imm.write_text(t, encoding="utf-8", newline="")

    # 7d (0.3.7). CHESHIRE_SFM_DIGEST=1: a digest of the scene (intrinsics, poses, landmarks, observations) at
    #     each stage of the incremental loop, one line each, so two runs can be compared stage by stage.
    eng7d = AV / "src/aliceVision/sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.cpp"
    t = eng7d.read_text(encoding="utf-8")
    if "step 7d" not in t:
        for old, new in STEP7D:
            if t.count(old) != 1:
                sys.exit("an anchor of the scene digest not found once in ReconstructionEngine_sequentialSfM.cpp (7d)")
            t = t.replace(old, new, 1)
    eng7d.write_text(t, encoding="utf-8", newline="")

    # 7e (0.3.7, 3b). The solve built from the SfM data directly (hip/port/sfm_ba/direct.inc): the camera
    #     blocks through upstream's own functions into a Problem that holds only them, the landmarks and
    #     observations as the solver's rows, evaluated by the fused projection without a cost function per
    #     observation. The program is createProblem's, so the result is the same bytes (CHESHIRE_BA_DIRECT=check
    #     compares on every solve). CHESHIRE_BA_DIRECT=0 builds the Problem as before.
    shutil.copy2(ROOT / "hip" / "port" / "sfm_ba" / "direct.inc", AV / "src/aliceVision/sfm/bundle/direct.inc")
    for rel, pairs in (("src/aliceVision/sfm/bundle/BundleAdjustmentCeres.hpp", STEP7E_HPP),
                       ("src/aliceVision/sfm/bundle/BundleAdjustmentCeres.cpp", STEP7E_CPP)):
        f7e = AV / rel
        t = f7e.read_text(encoding="utf-8")
        if "step 7e" not in t:
            for old, new in pairs:
                if t.count(old) != 1:
                    sys.exit("an anchor of the direct build not found once in " + rel + " (7e)")
                t = t.replace(old, new, 1)
        f7e.write_text(t, encoding="utf-8", newline="")

    # 7f (0.3.7, 4c). The bundle-adjustment solver's work per row and per landmark on the device
    #     (hip/port/sfm_ba/baDevice.hpp/.cu): the evaluation, the passes over the Jacobian, the landmark
    #     elimination into the reduced camera system and the back-substitution. The host keeps the
    #     trust-region loop, the vectors and the factorisation. Every value by the host's arithmetic
    #     (baArith.hpp, no contraction; --fmad=false on CUDA) and every sum in the host's order, so the
    #     result is the host solver's, byte for byte (CHESHIRE_BA_DEVICE=check compares on every solve it
    #     takes). CHESHIRE_BA_DEVICE=0 for the host alone.
    bg_dst = AV / "src/aliceVision/sfm/bundle/gpu"
    bg_dst.mkdir(parents=True, exist_ok=True)
    for f in ("baDevice.hpp", "baDevice.cu"):
        shutil.copy2(ROOT / "hip" / "port" / "sfm_ba" / f, bg_dst / f)
    cml7f = AV / "src/aliceVision/sfm/CMakeLists.txt"
    t = cml7f.read_text(encoding="utf-8")
    if "step 7f" not in t:
        for old, new in STEP7F_CMAKE:
            if t.count(old) != 1:
                sys.exit("an anchor of the device build not found once in sfm/CMakeLists.txt (7f)")
            t = t.replace(old, new, 1)
    cml7f.write_text(t, encoding="utf-8", newline="")

    # 7g (0.3.7). incrementalSfM's OpenMP threads sleep at once after a parallel region (Windows: LLVM's runtime;
    #     KMP_BLOCKTIME=0 in the environment at the top of aliceVision_main, before the runtime starts, so every team
    #     takes it - kmp_set_blocktime reached only the main thread's; it stays as the fallback). The default keeps
    #     them spinning 200 ms beside the single-threaded passes that follow; on the False Door that cost SfM about
    #     5 %. Only the timing changes. CHESHIRE_OMP_BLOCKTIME=<ms> for another time; a KMP_BLOCKTIME of the user's
    #     own wins.
    sfm7g = AV / "src/software/pipeline/main_incrementalSfM.cpp"
    t = sfm7g.read_text(encoding="utf-8")
    if "step 7g" not in t:
        for old, new in STEP7G:
            if t.count(old) != 1:
                sys.exit("an anchor of the OpenMP wait not found once in main_incrementalSfM.cpp (7g)")
            t = t.replace(old, new, 1)
    sfm7g.write_text(t, encoding="utf-8", newline="")

    # 7h (0.3.7). CHESHIRE_SFM_PROFILE=1: where incrementalSfM's time goes. The engine prints one line when the
    #     reconstruction ends (each phase timed at its call sites where they do not nest; "other" is the rest), main
    #     one line at the end (loading, the reconstruction, the alignment, the colours, the report, the saves).
    for rel, pairs in (("src/aliceVision/sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.cpp", STEP7H_ENGINE),
                       ("src/software/pipeline/main_incrementalSfM.cpp", STEP7H_MAIN)):
        f7h = AV / rel
        t = f7h.read_text(encoding="utf-8")
        if "step 7h" not in t:
            for old, new in pairs:
                if t.count(old) != 1:
                    sys.exit("an anchor of the SfM profile not found once in " + rel + " (7h)")
                t = t.replace(old, new, 1)
        f7h.write_text(t, encoding="utf-8", newline="")

    # 7i (0.3.7). colorizeTracks assigns each landmark to the first view, in its cardinality order, that observes
    #     it - upstream by one pass per view over the landmarks still unassigned (views x landmarks), here by each
    #     view's rank and one pass over the landmarks: the same assignment, each view's landmarks in the same order.
    col7i = AV / "src/aliceVision/sfmData/colorize.cpp"
    t = col7i.read_text(encoding="utf-8")
    if "step 7i" not in t:
        for old, new in STEP7I:
            if t.count(old) != 1:
                sys.exit("an anchor of the colour assignment not found once in colorize.cpp (7i)")
            t = t.replace(old, new, 1)
    col7i.write_text(t, encoding="utf-8", newline="")

    # 7j (0.3.7). Where upstream copied every landmark's id into a std::set to intersect a view's track list with it -
    #     the next views' scoring (per call), every view's resection (per view, in the parallel loop) and the local-BA
    #     graph's update - a byte per track id built once per use (landmark ids are track ids), and the view's sorted
    #     list filtered by it: the ids std::set_intersection copied, in the same order, without ~1.35 M set nodes.
    for rel, pairs in (("src/aliceVision/sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.cpp", STEP7J_ENGINE),
                       ("src/aliceVision/sfm/LocalBundleAdjustmentGraph.cpp", STEP7J_GRAPH)):
        f7j = AV / rel
        t = f7j.read_text(encoding="utf-8")
        if "step 7j" not in t:
            for old, new in pairs:
                if t.count(old) != 1:
                    sys.exit("an anchor of the landmark-id intersections not found once in " + rel + " (7j)")
                t = t.replace(old, new, 1)
        f7j.write_text(t, encoding="utf-8", newline="")

    # 7k (0.3.7). The multi-view triangulation without its critical sections and per-observation atomics: the tracks
    #     to triangulate in a parallel loop with a slot each, then the map in track order; each view's camera, pose
    #     and projection matrix once per call; each track's result in its own slot, applied to the scene's landmarks
    #     in track order. Every value as before, each track id written once: the same scene.
    tri7k = AV / "src/aliceVision/sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.cpp"
    t = tri7k.read_text(encoding="utf-8")
    if "step 7k" not in t:
        for old, new in STEP7K:
            if t.count(old) != 1:
                sys.exit("an anchor of the triangulation not found once in ReconstructionEngine_sequentialSfM.cpp (7k)")
            t = t.replace(old, new, 1)
    tri7k.write_text(t, encoding="utf-8", newline="")

    # 7m (0.3.7). The local-BA graph's landmark states on every core: each view's state once (upstream looked each
    #     observation's view up twice), the states computed in parallel, and _statePerLandmarkId refilled in id order
    #     with an end hint. The same states in the same map.
    g7m = AV / "src/aliceVision/sfm/LocalBundleAdjustmentGraph.cpp"
    t = g7m.read_text(encoding="utf-8")
    if "step 7m" not in t:
        for old, new in STEP7M:
            if t.count(old) != 1:
                sys.exit("an anchor of the graph states not found once in LocalBundleAdjustmentGraph.cpp (7m)")
            t = t.replace(old, new, 1)
        if "#include <unordered_map>" not in t:
            inc = "#include <algorithm>"
            if t.count(inc) != 1:
                sys.exit("the graph header include not found once in LocalBundleAdjustmentGraph.cpp (7m)")
            t = t.replace(inc, inc + "\n#include <unordered_map>  // cheshire: step 7m", 1)
    g7m.write_text(t, encoding="utf-8", newline="")

    # 8a (0.3.8). The .feat parse: a PointFeature file read in one go and parsed with std::from_chars instead of an
    #     istream_iterator over operator>>, the same floats to the bit (both round correctly; the False Door's 20 M
    #     features compared under MSVC and libstdc++). 42.5 s to 0.8 s for the False Door's features on 12 threads on
    #     Windows, where the stream's extraction serialises on its locale; every node that reads features gains.
    pf8a = AV / "src/aliceVision/feature/PointFeature.hpp"
    t = pf8a.read_text(encoding="utf-8")
    if "step 8a" not in t:
        for old, new in STEP8A:
            if t.count(old) != 1:
                sys.exit("an anchor of the feature read not found once in PointFeature.hpp (8a)")
            t = t.replace(old, new, 1)
    pf8a.write_text(t, encoding="utf-8", newline="")

    # 8b (0.3.8). 6n's direct read takes an 8-bit RGB file read as 8-bit RGB too (Image<RGBColor>: the SfM's colours,
    #     one full read per view, 37 s of the False Door's SfM), when upstream's path converts no colour and
    #     OpenImageIO's uint8 -> float -> uint8 gives every value back (checked once per process): the decoder's bytes,
    #     which are upstream's, without the float buffer. The check mode compares these byte for byte.
    io8b = AV / "src/aliceVision/image/io.cpp"
    t = io8b.read_text(encoding="utf-8")
    if "step 8b" not in t:
        for old, new in STEP8B:
            if t.count(old) != 1:
                sys.exit("an anchor of the 8-bit direct read not found once in image/io.cpp (8b)")
            t = t.replace(old, new, 1)
    io8b.write_text(t, encoding="utf-8", newline="")

    # 8c (0.3.8). The tracks: TracksBuilder::build marks the features of the matches per (view, describer) and makes
    #     their nodes in the order upstream's std::set of every match end iterated (the same node ids), finding each by
    #     index in the union instead of by a binary search; and the tracks' pyramid (computeTracksPyramidPerView) on
    #     every core, each view's index filled as before. The same tracks.
    for rel, pairs in (("src/aliceVision/track/TracksBuilder.cpp", STEP8C_BUILDER),
                       ("src/aliceVision/sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.cpp", STEP8C_PYRAMID)):
        f8c = AV / rel
        t = f8c.read_text(encoding="utf-8")
        if "step 8c" not in t:
            for old, new in pairs:
                if t.count(old) != 1:
                    sys.exit("an anchor of the tracks not found once in " + rel + " (8c)")
                t = t.replace(old, new, 1)
        f8c.write_text(t, encoding="utf-8", newline="")

    # 8d (0.3.8). AC-RANSAC: a histogram of a model's unsorted residuals bounds the NFA bestNFA could find for it; a
    #     model the bound puts at or above minNFA cannot be better, so its sort and scan are skipped (99.7 % of geometric
    #     filtering's models). The rest sort and scan as before. GeometricFilter reports CHESHIRE_ACR_BOUND_CHECK's count
    #     (both overloads of robustModelEstimation).
    for rel, pairs, count in (("src/aliceVision/robustEstimation/ACRansac.hpp", STEP8D_ACR, None),
                              ("src/aliceVision/matchingImageCollection/GeometricFilter.hpp", STEP8D_GF, {1: 2})):
        f8d = AV / rel
        t = f8d.read_text(encoding="utf-8")
        if "step 8d" not in t:
            for i, (old, new) in enumerate(pairs):
                want = (count or {}).get(i, 1)
                if t.count(old) != want:
                    sys.exit(f"an anchor of the AC-RANSAC bound not found {want} time(s) in {rel} (8d)")
                t = t.replace(old, new)
        f8d.write_text(t, encoding="utf-8", newline="")

    # 8e (0.3.8). The epipolar residuals of a model (FundamentalEpipolarDistanceError, the F and E geometric filters and
    #     SfM's initial pair) in one vectorised loop with Eigen's arithmetic, operation for operation; a self-test on first
    #     use falls back to the per-point loop where the bits differ. GeometricFilter reports CHESHIRE_ACR_RESIDUALS_CHECK's
    #     count (both overloads). After 8d, whose report line it follows.
    for rel, pairs, count in (("src/aliceVision/multiview/relativePose/FundamentalError.hpp", STEP8E_FE, None),
                              ("src/aliceVision/multiview/RelativePoseKernel.hpp", STEP8E_RPK, None),
                              ("src/aliceVision/matchingImageCollection/GeometricFilter.hpp", STEP8E_GF, {1: 2})):
        f8e = AV / rel
        t = f8e.read_text(encoding="utf-8")
        if "step 8e" not in t:
            for i, (old, new) in enumerate(pairs):
                want = (count or {}).get(i, 1)
                if t.count(old) != want:
                    sys.exit(f"an anchor of the epipolar residuals not found {want} time(s) in {rel} (8e)")
                t = t.replace(old, new)
        f8e.write_text(t, encoding="utf-8", newline="")

    # 8f (0.3.8). PrepareDenseScene's EXR files: OpenImageIO writes them uncompressed into memory and their ZIP chunks are
    #     deflated with libdeflate (hip/port/sgm_fused/cheshireExr.cpp.txt), where OpenEXR before 3.2 (the Linux bundles)
    #     deflates with zlib at less than half the speed. The pixels are the same; only the deflate streams differ.
    #     io.cpp takes that path inside PrepareDenseScene's ExrDeflateWriteScope. io.cpp and main_prepareDenseScene.cpp
    #     are both in TRACKED.
    for rel, pairs in (("src/aliceVision/image/io.cpp", STEP8F_IO),
                       ("src/software/pipeline/main_prepareDenseScene.cpp", STEP8F_PDS)):
        f8f = AV / rel
        t = f8f.read_text(encoding="utf-8")
        if "step 8f" not in t:
            for old, new in pairs:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the deflate writer not found once in {rel} (8f)")
                t = t.replace(old, new, 1)
        f8f.write_text(t, encoding="utf-8", newline="")

    # 8g (0.3.8). PrepareDenseScene's undistortion on the device: CheshireRemap (hip/port/cheshireremap, built into the
    #     image library like CheshireJPG) runs Sampler2d<SamplerLinear>'s arithmetic per output pixel without fused
    #     operations, so the image is the CPU loop's to the bit. cheshireUndistort.{hpp,cpp} (the remapper pool and the
    #     switches) are copied next to cheshireExr; UndistortImage takes the device inside PrepareDenseScene's
    #     DeviceUndistortScope for RGBA float images with a cached map; CHESHIRE_UNDISTORT_DEVICE_CHECK=1 compares.
    shutil.copy2(ROOT / "hip" / "port" / "cheshireremap" / "cheshireUndistort.hpp.txt", AV / "src/aliceVision/image/cheshireUndistort.hpp")
    shutil.copy2(ROOT / "hip" / "port" / "cheshireremap" / "cheshireUndistort.cpp.txt", AV / "src/aliceVision/image/cheshireUndistort.cpp")
    for rel, pairs in (("src/aliceVision/image/CMakeLists.txt", STEP8G_IMAGE_CMAKE),
                       ("src/aliceVision/camera/cameraUndistortImage.hpp", STEP8G_UNDISTORT),
                       ("src/software/pipeline/main_prepareDenseScene.cpp", STEP8G_PDS)):
        f8g = AV / rel
        t = f8g.read_text(encoding="utf-8")
        if "step 8g" not in t:
            for old, new in pairs:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the device undistortion not found once in {rel} (8g)")
                t = t.replace(old, new, 1)
        f8g.write_text(t, encoding="utf-8", newline="")

    # 9a (after 0.3.9). NACRANSAC, the AC-RANSAC of the new SfM nodes (SfMExpanding's resection, RelativePoseEstimating),
    #     takes 8d's bound and the key sort: a model the bound shows cannot beat minNFA skips the sort and bestNFA2's
    #     scan, and the rest sort their residual bits; a negative, -0.0 or NaN residual sorts the pairs as upstream does.
    #     8d's buckets get the table for residuals used as they are (NACRANSAC takes no root). Both programs report
    #     CHESHIRE_ACR_BOUND_CHECK's count (SfMExpanding's from the sfm library, where its resections run). After 8d,
    #     whose text the ACRansac.hpp anchors are.
    for rel, pairs in (("src/aliceVision/robustEstimation/ACRansac.hpp", STEP9A_ACR),
                       ("src/aliceVision/robustEstimation/NACRansac.hpp", STEP9A_NACR),
                       ("src/aliceVision/sfm/pipeline/expanding/ExpansionProcess.cpp", STEP9A_EXPPROC),
                       ("src/software/pipeline/main_relativePoseEstimating.cpp", STEP9A_RPE)):
        f9a = AV / rel
        t = f9a.read_text(encoding="utf-8")
        if "step 9a" not in t:
            for old, new in pairs:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of NACRANSAC's bound not found once in {rel} (9a)")
                t = t.replace(old, new, 1)
        f9a.write_text(t, encoding="utf-8", newline="")

    # 9b (after 0.3.9). NACRANSAC's iterations in speculative batches on every core when its caller runs on one thread,
    #     with the loop's answer: the draws in order, the models fitted and scored in parallel, the results taken in
    #     order, and on a change of pool, mode or count the later iterations dropped and the generator restored.
    #     SfMExpanding's single-view rounds stop opening a parallel region, so their resection is such a caller.
    #     CHESHIRE_ACR_BATCH=0 keeps the loop; CHESHIRE_ACR_BATCH_CHECK=1 compares every call with the loop, reported
    #     from the sfm library. After 9a, whose text the anchors are.
    for rel, pairs in (("src/aliceVision/robustEstimation/NACRansac.hpp", STEP9B_NACR),
                       ("src/aliceVision/sfm/pipeline/expanding/ExpansionChunk.cpp", STEP9B_CHUNK),
                       ("src/aliceVision/sfm/pipeline/expanding/ExpansionProcess.cpp", STEP9B_EXPPROC)):
        f9b = AV / rel
        t = f9b.read_text(encoding="utf-8")
        if "step 9b" not in t:
            for old, new in pairs:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of NACRANSAC's batches not found once in {rel} (9b)")
                t = t.replace(old, new, 1)
        f9b.write_text(t, encoding="utf-8", newline="")

    # 9c (after 0.3.9). 5n's generator per task for SfMExpanding's triangulation: each track's LO-RANSAC draws from its
    #     own generator, derived from (the caller's seed, triangulation, the track, the call), instead of the one the
    #     OpenMP loop shared, so SfMExpanding is the same on every run and every thread count. CHESHIRE_SFM_TASK_SEED=0
    #     restores the shared generator, as for the legacy engine. deterministic.hpp is 5n's copy.
    for rel, pairs in (("src/aliceVision/sfm/pipeline/expanding/SfmTriangulation.hpp", STEP9C_TRI_HPP),
                       ("src/aliceVision/sfm/pipeline/expanding/SfmTriangulation.cpp", STEP9C_TRI_CPP)):
        f9c = AV / rel
        t = f9c.read_text(encoding="utf-8")
        if "step 9c" not in t:
            for old, new in pairs:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the triangulation's generators not found once in {rel} (9c)")
                t = t.replace(old, new, 1)
        f9c.write_text(t, encoding="utf-8", newline="")

    # 9d (after 0.3.9). ExportImages as PrepareDenseScene: one image per thread on every core (CHESHIRE_EXPORT_THREADS),
    #     its EXR files at ZIP level 1 (CHESHIRE_EXPORT_EXR_COMPRESSION, "default" for upstream's) and deflated with
    #     libdeflate inside 8f's scope. The same pixels.
    f9d = AV / "src/software/utils/main_exportImages.cpp"
    t = f9d.read_text(encoding="utf-8")
    if "step 9d" not in t:
        for old, new in STEP9D_EXPORT:
            if t.count(old) != 1:
                sys.exit("an anchor of ExportImages' threads not found once in main_exportImages.cpp (9d)")
            t = t.replace(old, new, 1)
    f9d.write_text(t, encoding="utf-8", newline="")

    # 9e (after 0.3.9). dataio/json.hpp's map conversions (flat_map, unordered_map and map from [key, value] arrays) read
    #     the arrays by reference instead of copying them: the tracks file's whole DOM was copied once per load, then
    #     every pair. All three occurrences of each line; the same values in the same order.
    f9e = AV / "src/aliceVision/dataio/json.hpp"
    t = f9e.read_text(encoding="utf-8")
    if "step 9e" not in t:
        for old, new in STEP9E_JSON:
            if t.count(old) != 3:
                sys.exit("the JSON map conversions not found three times in dataio/json.hpp (9e)")
            t = t.replace(old, new)
    f9e.write_text(t, encoding="utf-8", newline="")

    # 9g (after 0.3.9). ExportImages builds the warp map of each camera pair two views or more share once, before the
    #     images, by the function its per-image map now also comes from (CHESHIRE_EXPORT_MAP_CACHE_MB caps their memory,
    #     0 for upstream's map per image). After 9d, whose text two of the anchors are.
    f9g = AV / "src/software/utils/main_exportImages.cpp"
    t = f9g.read_text(encoding="utf-8")
    if "step 9g" not in t:
        for old, new in STEP9G_EXPORT:
            if t.count(old) != 1:
                sys.exit("an anchor of ExportImages' shared maps not found once in main_exportImages.cpp (9g)")
            t = t.replace(old, new, 1)
    f9g.write_text(t, encoding="utf-8", newline="")

    # 9h (after 0.3.9). The tracks file is parsed straight into plain structs with Boost.JSON's parse_into, the numbers
    #     from the same parser as the DOM's; a file the structs cannot hold takes the DOM's way.
    #     CHESHIRE_TRACKS_PARSE_INTO=0 always takes the DOM; CHESHIRE_TRACKS_PARSE_INTO_CHECK=1 takes both and compares.
    f9h = AV / "src/aliceVision/track/trackIO.cpp"
    t = f9h.read_text(encoding="utf-8")
    if "step 9h" not in t:
        for old, new in STEP9H_TRACKIO:
            if t.count(old) != 1:
                sys.exit("an anchor of the tracks file's parse not found once in trackIO.cpp (9h)")
            t = t.replace(old, new, 1)
    f9h.write_text(t, encoding="utf-8", newline="")

    # 9i (after 0.3.9). ExportImages' profile: CHESHIRE_EXPORT_PROFILE=1 prints the thread-seconds of reading, the mask
    #     and exposure, the warp and writing, as CHESHIRE_PDS_PROFILE does for PrepareDenseScene. After 9g.
    f9i = AV / "src/software/utils/main_exportImages.cpp"
    t = f9i.read_text(encoding="utf-8")
    if "step 9i" not in t:
        for old, new in STEP9I_PROFILE:
            if t.count(old) != 1:
                sys.exit("an anchor of ExportImages' profile not found once in main_exportImages.cpp (9i)")
            t = t.replace(old, new, 1)
    f9i.write_text(t, encoding="utf-8", newline="")

    # 9j (after 0.3.9). The 5-point solver's nullspace of exactly five correspondences by Householder QR, opt-in with
    #     CHESHIRE_QR_NULLSPACE5=1 (docs/17's lever, as CHESHIRE_QR_NULLSPACE is the 7-point solver's): the same essential
    #     matrices to rounding, not to the bit, so not the default. RelativePoseEstimating runs it most.
    f9j = AV / "src/aliceVision/multiview/relativePose/Essential5PSolver.cpp"
    t = f9j.read_text(encoding="utf-8")
    if "step 9j" not in t:
        for old, new in STEP9J_E5:
            if t.count(old) != 1:
                sys.exit("an anchor of the 5-point solver's nullspace not found once in Essential5PSolver.cpp (9j)")
            t = t.replace(old, new, 1)
    f9j.write_text(t, encoding="utf-8", newline="")

    # 9k (after 0.3.9). The tracks file's parse (9h) announces its path once per process, so the gate can tell the new
    #     SfM nodes ran it.
    f9k = AV / "src/aliceVision/track/trackIO.cpp"
    t = f9k.read_text(encoding="utf-8")
    if "step 9k" not in t:
        for old, new in STEP9K_TRACKIO:
            if t.count(old) != 1:
                sys.exit("an anchor of the tracks file's announcement not found once in trackIO.cpp (9k)")
            t = t.replace(old, new, 1)
    f9k.write_text(t, encoding="utf-8", newline="")

    # 9l (after 0.3.9). SfMBootStrapping takes Meshroom 2025.1's command line: --method optional, inferred as 2025.1's own
    #     binary chooses when absent.
    f9l = AV / "src/software/pipeline/main_sfmBootstrapping.cpp"
    t = f9l.read_text(encoding="utf-8")
    if "step 9l" not in t:
        for old, new in STEP9L_BOOTSTRAP:
            if t.count(old) != 1:
                sys.exit("an anchor of SfMBootStrapping's --method not found once in main_sfmBootstrapping.cpp (9l)")
            t = t.replace(old, new, 1)
    f9l.write_text(t, encoding="utf-8", newline="")

    # 10a (after 0.4.0). FeatureMatching's GPU search and geometric filter at the same time: the thread that drives the
    #     GPU searches the chunk's pairs in upstream's order while the other cores filter each searched pair by upstream's
    #     own steps (hip/port/gpu_matcher/featureMatchingOverlap.hpp; robustModelEstimation's loop body becomes
    #     robustModelEstimationOne, which both call). Only when every view takes the GPU matcher, whose Build never reads
    #     the generator, so each pair's filter copies the generator state upstream's would. CHESHIRE_FM_OVERLAP=0 for one
    #     after the other. Before 6q, which gives the new header its env.h include.
    shutil.copy2(ROOT / "hip" / "port" / "gpu_matcher" / "featureMatchingOverlap.hpp",
                 AV / "src/aliceVision/matching/gpu/featureMatchingOverlap.hpp")
    for f10a, steps10a in ((AV / "src/aliceVision/matchingImageCollection/GeometricFilter.hpp", STEP10A_GEOMETRIC),
                           (AV / "src/aliceVision/matching/RegionsMatcher.cpp", STEP10A_REGIONS),
                           (AV / "src/software/pipeline/main_featureMatching.cpp", STEP10A_MAIN)):
        t = f10a.read_text(encoding="utf-8")
        if "step 10a" not in t:
            for old, new in steps10a:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of FeatureMatching's overlap not found once in {f10a.name} (10a)")
                t = t.replace(old, new, 1)
        f10a.write_text(t, encoding="utf-8", newline="")

    # 10b (after 0.4.0). The regions load on every core (CHESHIRE_REGIONS_THREADS=3 is upstream's), and a .desc file
    #     whose descriptors are the vector's in one read (CHESHIRE_DESC_READ=0 for upstream's loop). The same regions.
    for f10b, steps10b in ((AV / "src/aliceVision/feature/Descriptor.hpp", STEP10B_DESC),
                           (AV / "src/aliceVision/sfm/pipeline/regionsIO.cpp", STEP10B_REGIONS)):
        t = f10b.read_text(encoding="utf-8")
        if "step 10b" not in t:
            for old, new in steps10b:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the regions' load not found once in {f10b.name} (10b)")
                t = t.replace(old, new, 1)
        f10b.write_text(t, encoding="utf-8", newline="")

    # 10c (after 0.4.0). TracksBuilding writes a binary copy of the tracks file it has just written, parsed as every
    #     reader parses it, and the readers (RelativePoseEstimating once per chunk, SfMBootStrapping, SfMExpanding...)
    #     take it when it was made from the bytes the file holds now. After 9h, whose parse it reuses.
    #     CHESHIRE_TRACKS_SIDECAR=0 for none, CHESHIRE_TRACKS_SIDECAR_CHECK=1 to compare with the parse.
    for f10c, steps10c in ((AV / "src/aliceVision/track/trackIO.cpp", STEP10C_TRACKIO),
                           (AV / "src/aliceVision/track/trackIO.hpp", STEP10C_TRACKIO_HPP),
                           (AV / "src/software/pipeline/main_tracksBuilding.cpp", STEP10C_BUILDING)):
        t = f10c.read_text(encoding="utf-8")
        if "step 10c" not in t:
            for old, new in steps10c:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the tracks file's binary copy not found once in {f10c.name} (10c)")
                t = t.replace(old, new, 1)
        f10c.write_text(t, encoding="utf-8", newline="")

    # 10d (after 0.4.0). SfM's residual statistics (computeResidualsMeanMedian) and outlier filters
    #     (removeOutliersWithPixelResidualError, eraseUnstablePoses' counts) on every core, with upstream's results: the
    #     same residual vector, the same landmarks tested and erased by upstream's walk, the same integer counts.
    #     CHESHIRE_SFM_FILTER_THREADS=1 for upstream's loops, CHESHIRE_SFM_FILTER_CHECK=1 to compare.
    for f10d, steps10d in ((AV / "src/aliceVision/sfm/sfmStatistics.cpp", STEP10D_STATS),
                           (AV / "src/aliceVision/sfm/sfmFilters.cpp", STEP10D_FILTERS)):
        t = f10d.read_text(encoding="utf-8")
        if "step 10d" not in t:
            for old, new in steps10d:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the SfM filters' threads not found once in {f10d.name} (10d)")
                t = t.replace(old, new, 1)
        f10d.write_text(t, encoding="utf-8", newline="")

    # 10e (after 0.4.0). A depth map camera's T cameras, and its tiles', from that camera's own landmarks listed once
    #     per process (MultiViewParams::cheshireLandmarksPerCamera), not by walking every landmark per camera and per
    #     tile; the same landmarks in the same order. 10f: MultiViewParams lists the images folder once instead of once
    #     per view. CHESHIRE_DEPTHMAP_TCAMS_LISTS=0 / _CHECK=1, CHESHIRE_IMAGES_FOLDER_INDEX=0.
    for f10e, steps10e, tag in ((AV / "src/aliceVision/mvsUtils/MultiViewParams.hpp", STEP10E_MVP_HPP, "step 10e"),
                                (AV / "src/aliceVision/mvsUtils/MultiViewParams.cpp", STEP10E_MVP, "step 10e"),
                                (AV / "src/aliceVision/depthMap/DepthMapEstimator.cpp", STEP10E_DME, "step 10e")):
        t = f10e.read_text(encoding="utf-8")
        if tag not in t:
            for old, new in steps10e:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the depth map T cameras' lists not found once in {f10e.name} (10e/10f)")
                t = t.replace(old, new, 1)
        f10e.write_text(t, encoding="utf-8", newline="")

    # 10h (after 0.4.0). A tile's SGM depth list (SgmDepthList's two walks over every landmark) from its R camera's
    #     own landmarks, 10e's per-camera lists now kept by the estimator and carried by each tile; the same landmarks
    #     in the same order. CHESHIRE_DEPTHMAP_DEPTHLIST_LISTS=0 / _CHECK=1. After 10e, whose text is the anchor.
    for f10h, steps10h in ((AV / "src/aliceVision/depthMap/Tile.hpp", STEP10H_TILE),
                           (AV / "src/aliceVision/depthMap/DepthMapEstimator.hpp", STEP10H_DME_HPP),
                           (AV / "src/aliceVision/depthMap/DepthMapEstimator.cpp", STEP10H_DME),
                           (AV / "src/aliceVision/depthMap/SgmDepthList.cpp", STEP10H_SGMLIST)):
        t = f10h.read_text(encoding="utf-8")
        if "step 10h" not in t:
            for old, new in steps10h:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the tiles' depth lists not found once in {f10h.name} (10h)")
                t = t.replace(old, new, 1)
        f10h.write_text(t, encoding="utf-8", newline="")

    # 10i (after 0.4.0). The new engine's next-best-views ranking (ExpansionPolicyLegacy) a total order, score then view
    #     id, as 5n made the legacy engine's; CHESHIRE_SFM_VIEW_TIEBREAK=0 for upstream's comparator. Before 6q, which
    #     gives the file its env.h include.
    f10i = AV / "src/aliceVision/sfm/pipeline/expanding/ExpansionPolicyLegacy.cpp"
    t = f10i.read_text(encoding="utf-8")
    if "step 10i" not in t:
        for old, new in STEP10I_POLICY:
            if t.count(old) != 1:
                sys.exit("an anchor of the next-best-views ranking not found once in ExpansionPolicyLegacy.cpp (10i)")
            t = t.replace(old, new, 1)
    f10i.write_text(t, encoding="utf-8", newline="")

    # 10j (after 0.4.0). A depth map tile without a wait for the device on the host: the fused SGM pass's column minima in
    #     the stream's own buffer (hip/port/sgm_fused/loop.cu.txt, applied in 1d; Sgm's axis accumulator gets a second
    #     row), the colour optimisation's textures kept per buffer, and an event before _depths_hmh is refilled.
    #     CHESHIRE_DEPTHMAP_TILE_OVERLAP=0. After 1g (Sgm.cpp's stage syncs) and before 6q (the env.h includes).
    for f10j, steps10j in ((AV / "src/aliceVision/depthMap/Sgm.hpp", STEP10J_SGM_HPP),
                           (AV / "src/aliceVision/depthMap/Sgm.cpp", STEP10J_SGM),
                           (AV / "src/aliceVision/depthMap/cuda/planeSweeping/deviceDepthSimilarityMap.cu", STEP10J_DDSM)):
        t = f10j.read_text(encoding="utf-8")
        if "step 10j" not in t:
            for old, new in steps10j:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the tiles' overlap not found once in {f10j.name} (10j)")
                t = t.replace(old, new, 1)
        f10j.write_text(t, encoding="utf-8", newline="")

    # 10k (after 0.4.0). DepthMap's batches overlap: a batch's maps written on their own thread, from a second set of the
    #     tiles' page-locked results, while the next batch runs, and the next batch's new images decoded into the image
    #     cache while the device runs this batch's tiles; MultiViewParams reads the images' headers on every core before
    #     its per-camera loop. CHESHIRE_DEPTHMAP_BATCH_OVERLAP=0, CHESHIRE_IMAGES_METADATA_PARALLEL=0. After 5t, 5u, 10f,
    #     10h and 10j, whose text is around the anchors, and before 6q (the env.h includes).
    for f10k, steps10k in ((AV / "src/aliceVision/depthMap/DepthMapEstimator.cpp", STEP10K_DME),
                           (AV / "src/aliceVision/mvsUtils/MultiViewParams.cpp", STEP10K_MVP)):
        t = f10k.read_text(encoding="utf-8")
        if "step 10k" not in t:
            for old, new in steps10k:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the batches' overlap not found once in {f10k.name} (10k)")
                t = t.replace(old, new, 1)
        f10k.write_text(t, encoding="utf-8", newline="")

    # 11a (after 0.4.1). DepthMap's colour distances without double precision: euclideanDist3 calls cheshireLen3, HIP's
    #     norm3df (OCML's len3) with the largest magnitude's frexp exponent read from its bits where the library converts
    #     it to a double for it - the same integer for every normal float, so the same result (hip/tests/len3). Two FP64
    #     instructions fewer per colour distance, two distances per refine sample. HIP only; CHESHIRE_DEPTHMAP_LEN3=0.
    #     Before 6q (the env.h includes).
    for f11a, steps11a in ((AV / "src/aliceVision/depthMap/cuda/device/color.cuh", STEP11A_COLOR),
                           (AV / "src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolume.cu", STEP11A_DSV)):
        t = f11a.read_text(encoding="utf-8")
        if "step 11a" not in t:
            for old, new in steps11a:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the colour distances not found once in {f11a.name} (11a)")
                t = t.replace(old, new, 1)
        f11a.write_text(t, encoding="utf-8", newline="")

    # 11b (after 0.4.1). The patch samples' projections with an exact reciprocal: Markstein's correction of v_rcp_f32,
    #     the correctly rounded 1/z for every z in [2^-126, 2^126) but the all-ones significand, which take the division
    #     (hip/tests/rcp). The six per-sample project3DPoint calls of the two patch NCCs (Patch.cuh), the others unchanged.
    #     HIP only; CHESHIRE_DEPTHMAP_RCP=0. After 11a (its launcher lines are the anchors), before 6q.
    for f11b, steps11b in ((AV / "src/aliceVision/depthMap/cuda/device/matrix.cuh", STEP11B_MATRIX),
                           (AV / "src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolume.cu", STEP11B_DSV)):
        t = f11b.read_text(encoding="utf-8")
        if "step 11b" not in t:
            for old, new in steps11b:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the projections' reciprocals not found once in {f11b.name} (11b)")
                t = t.replace(old, new, 1)
        f11b.write_text(t, encoding="utf-8", newline="")
    f11b = AV / "src/aliceVision/depthMap/cuda/device/Patch.cuh"
    t = f11b.read_text(encoding="utf-8")
    if "step 11b" not in t:
        for old, new in STEP11B_PATCH_ALL:
            if t.count(old) != 3:
                sys.exit("the patch samples' projections not found three times in Patch.cuh (11b)")
            t = t.replace(old, new)
    f11b.write_text(t, encoding="utf-8", newline="")

    # 11c (after 0.4.1). The colour optimisation's angles without double precision: angleBetwABandAC's acos in
    #     float-float from IEEE operations only, used where every value within 2^-40 of the estimate rounds to the same
    #     float, upstream's double path otherwise (hip/tests/acos: all 2^32 inputs). HIP only; CHESHIRE_DEPTHMAP_ACOS=0.
    #     After 10j (its includes are the anchor) and 11b (matrix.cuh), before 6q.
    for f11c, steps11c in ((AV / "src/aliceVision/depthMap/cuda/device/matrix.cuh", STEP11C_MATRIX),
                           (AV / "src/aliceVision/depthMap/cuda/planeSweeping/deviceDepthSimilarityMap.cu", STEP11C_DDSM)):
        t = f11c.read_text(encoding="utf-8")
        if "step 11c" not in t:
            for old, new in steps11c:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the colour optimisation's angles not found once in {f11c.name} (11c)")
                t = t.replace(old, new, 1)
        f11c.write_text(t, encoding="utf-8", newline="")

    # 12a (after 0.4.2). The depth map's image uploads on a stream of their own: a cache slot that already holds an image
    #     of the size is refilled in place (kept array, texture, level textures and buffers; the same kernels and copies on
    #     a non-blocking stream), without upstream's allocations, frees, per-level texture teardowns and device-wide waits,
    #     which on HIP all wait for the whole device. The enabler of 12b (uploads during the previous batch's tiles). HIP
    #     only; CHESHIRE_DEPTHMAP_UPLOAD_STREAM=0. After 6d (the device downscale, DeviceCache.cpp's anchor), before 6q.
    cu12a = AV / "src/aliceVision/depthMap/cuda"
    for f12a, steps12a in ((cu12a / "imageProcessing/deviceMipmappedArray.hpp", STEP12A_MA_HPP),
                           (cu12a / "imageProcessing/deviceMipmappedArray.cu", STEP12A_MA_CU),
                           (cu12a / "host/DeviceMipmapImage.hpp", STEP12A_DMI_HPP),
                           (cu12a / "host/DeviceMipmapImage.cpp", STEP12A_DMI_CPP),
                           (cu12a / "host/DeviceCache.hpp", STEP12A_DC_HPP),
                           (cu12a / "host/DeviceCache.cpp", STEP12A_DC_CPP)):
        t = f12a.read_text(encoding="utf-8")
        if "step 12a" not in t:
            for old, new in steps12a:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the uploads' stream not found once in {f12a.name} (12a)")
                t = t.replace(old, new, 1)
            if f12a.name == "DeviceMipmapImage.cpp":
                # the level textures are made with the array, in fill() and fillFromDevice()
                mk = "    cuda_createMipmappedArrayTexture(&_textureObject, _mipmappedArray, _levels);\n"
                if t.count(mk) != 2:
                    sys.exit("the texture creations of fill() and fillFromDevice() not found twice in DeviceMipmapImage.cpp (12a)")
                t = t.replace(mk, mk + "#ifdef CHESHIRE_HIP\n    cheshireMakeLevelTextures();  // cheshire (step 12a)\n#endif\n")
        f12a.write_text(t, encoding="utf-8", newline="")

    # 12b (after 0.4.2). The next batch's images uploaded during this batch's tiles: after each tile is queued, once the
    #     images decoded ahead (10k) are in the image cache, one is uploaded into the slot the device cache's next insertion
    #     would take, when that slot holds no camera of the running batch and can be refilled in place (12a). The next
    #     batch finds them on the device. HIP only; CHESHIRE_DEPTHMAP_PREFETCH=0. After 10k and 12a, before 6q.
    for f12b, steps12b in ((cu12a / "host/LRUCache.hpp", STEP12B_LRU),
                           (cu12a / "host/DeviceCache.hpp", STEP12B_DC_HPP),
                           (cu12a / "host/DeviceCache.cpp", STEP12B_DC_CPP),
                           (AV / "src/aliceVision/depthMap/DepthMapEstimator.cpp", STEP12B_DME)):
        t = f12b.read_text(encoding="utf-8")
        if "step 12b" not in t:
            for old, new in steps12b:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the uploads during the tiles not found once in {f12b.name} (12b)")
                t = t.replace(old, new, 1)
        f12b.write_text(t, encoding="utf-8", newline="")

    # 12c (after 0.4.2). A batch's load uploads each image of a group as soon as it is decoded, in the order they
    #     finish, while the rest of the group decodes, each file on its worker's thread (the first batch's 24 images on
    #     a False Door chunk). HIP only;
    #     CHESHIRE_DEPTHMAP_LOAD_PIPELINE=0. After 12b, before 6q.
    f12c = AV / "src/aliceVision/depthMap/DepthMapEstimator.cpp"
    t = f12c.read_text(encoding="utf-8")
    if "step 12c" not in t:
        for old, new in STEP12C_DME:
            if t.count(old) != 1:
                sys.exit("an anchor of the pipelined loads not found once in DepthMapEstimator.cpp (12c)")
            t = t.replace(old, new, 1)
    f12c.write_text(t, encoding="utf-8", newline="")
    # 12c: whether an image is in the image cache, for the group's upload of those before its decodes start
    f12c = AV / "src/aliceVision/mvsUtils/ImagesCache.hpp"
    t = f12c.read_text(encoding="utf-8")
    if "step 12c" not in t:
        a12c = "    const std::string& getImagePath(int camId) const { return _imagesNames.at(camId); }\n"
        if t.count(a12c) != 1:
            sys.exit("getImagePath not found once in ImagesCache.hpp (12c)")
        t = t.replace(a12c, a12c +
                      "    /// cheshire (step 12c): whether a camera's image is in the cache now (nothing is loaded)\n"
                      "    bool cheshireCached(int camId)\n"
                      "    {\n"
                      "        std::lock_guard<std::mutex> lock(_slotMutex);\n"
                      "        return _camIdMapId[camId] != -1;\n"
                      "    }\n", 1)
    f12c.write_text(t, encoding="utf-8", newline="")

    # 13a (after 0.4.2). The 7-point fits four at a time: Eigen's JacobiSVD<Mat9> in AVX2 lanes, the same bits
    #     (hip/port/acr_lanes/cheshireJacobiSvd9.hpp; harness hip/tests/jacobi), and AC-RANSAC drawing samples ahead,
    #     rewinding the generator when the sampling changes. CHESHIRE_ACR_SVD_LANES=0. After 8d, 8e and 9a.
    shutil.copy2(ROOT / "hip" / "port" / "acr_lanes" / "cheshireJacobiSvd9.hpp", AV / "src/aliceVision/numeric/cheshireJacobiSvd9.hpp")
    for rel13a, steps13a in (("src/aliceVision/multiview/relativePose/Fundamental7PSolver.hpp", STEP13A_F7_HPP),
                             ("src/aliceVision/multiview/relativePose/Fundamental7PSolver.cpp", STEP13A_F7_CPP),
                             ("src/aliceVision/multiview/RelativePoseKernel.hpp", STEP13A_RPK),
                             ("src/aliceVision/robustEstimation/ACRansac.hpp", STEP13A_ACR),
                             ("src/aliceVision/matchingImageCollection/GeometricFilter.hpp", STEP13A_GF)):
        f13a = AV / rel13a
        t = f13a.read_text(encoding="utf-8")
        if "step 13a" not in t:
            for old, new in steps13a:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the four-lane 7-point fits not found once in {f13a.name} (13a)")
                t = t.replace(old, new, 1)
            if f13a.name == "Fundamental7PSolver.cpp":
                # cheshireSolve4: after the lanes' nullspaces, solve()'s own per-sample statements, the same text
                a13 = t.index("    Mat3 F1 = Map<RMat3>(f1.data());\n")
                e13 = "        models.emplace_back(F1 + roots[kk] * F2);\n"
                b13 = t.index(e13, a13) + len(e13)
                tail13 = "".join("    " + line if line.strip() else line for line in t[a13:b13].splitlines(keepends=True))
                s13 = "void Fundamental7PSphericalSolver::solve("
                if t.count(s13) != 1:
                    sys.exit("the spherical solver's solve() not found once in Fundamental7PSolver.cpp (13a)")
                t = t.replace(s13, STEP13A_F7_SOLVE4_HEAD + tail13 + STEP13A_F7_SOLVE4_TAIL + s13, 1)
            if f13a.name == "GeometricFilter.hpp":
                if t.count(STEP13A_GF_REPORT[0]) != 2:
                    sys.exit("8e's two reports not found in GeometricFilter.hpp (13a)")
                t = t.replace(STEP13A_GF_REPORT[0], STEP13A_GF_REPORT[0] + STEP13A_GF_REPORT[1])
        f13a.write_text(t, encoding="utf-8", newline="")

    # 14a (after 0.4.3). FeatureMatching's search loop keeps every view's descriptors on the device once for all its
    #     searches (gpu::ResidentScope, hip/port/gpu_matcher): no upload per search, the database built from the same
    #     copy. The scope's two entry points live beside cheshireGpuSearches, so a build without the GPU matcher links.
    #     CHESHIRE_GPU_MATCHER_RESIDENT=0.
    f14a = AV / "src/aliceVision/matching/RegionsMatcher.cpp"
    t = f14a.read_text(encoding="utf-8")
    if "step 14a" not in t:
        a14a = "std::unique_ptr<IRegionsMatcher> createRegionsMatcher(std::mt19937& randomNumberGenerator,\n"
        if t.count(a14a) != 1:
            sys.exit("createRegionsMatcher not found once in RegionsMatcher.cpp (14a)")
        t = t.replace(a14a, r"""// cheshire (step 14a): the GPU matcher's resident descriptors for FeatureMatching's search loop (featureMatchingOverlap.hpp)
void* cheshireResidentBegin()
{
#ifdef ALICEVISION_HAVE_GPU_MATCHER
    return new gpu::ResidentScope();
#else
    return nullptr;
#endif
}

void cheshireResidentEnd(void* scope)
{
#ifdef ALICEVISION_HAVE_GPU_MATCHER
    delete static_cast<gpu::ResidentScope*>(scope);
#else
    (void)scope;
#endif
}

""" + a14a, 1)
    f14a.write_text(t, encoding="utf-8", newline="")

    # 14b (after 0.4.3). FeatureMatching's search loop queues the next pair's search on the GPU (KnnMatcher::searchAsync,
    #     hip/port/gpu_matcher) before this pair's matches are filtered, so the GPU searches while the host runs the ratio
    #     test and the deduplication. The hook through RegionsMatcher.hpp is a no-op for every other matcher.
    #     CHESHIRE_GPU_MATCHER_AHEAD=0.
    f14b = AV / "src/aliceVision/matching/RegionsMatcher.hpp"
    t = f14b.read_text(encoding="utf-8")
    if "step 14b" not in t:
        for old, new in STEP14B_RM:
            if t.count(old) != 1:
                sys.exit("an anchor of the queued searches not found once in RegionsMatcher.hpp (14b)")
            t = t.replace(old, new, 1)
    f14b.write_text(t, encoding="utf-8", newline="")

    # 15a (0.4.4 packaging). GPU SIFT only where the PopSIFT library loaded in the process carries a code object for the
    #     card: a card without one (Vega, a chip newer than the build) would fail on PopSIFT's own threads, where nothing
    #     can catch it, so ImageDescriber_SIFT takes CPU SIFT there and says so. After 5c (the keypoint sort).
    for rel15a, steps15a in (("src/aliceVision/feature/sift/ImageDescriber_SIFT_popSIFT.hpp", STEP15A_PS_HPP),
                             ("src/aliceVision/feature/sift/ImageDescriber_SIFT_popSIFT.cpp", STEP15A_PS_CPP),
                             ("src/aliceVision/feature/sift/ImageDescriber_SIFT.hpp", STEP15A_SIFT_HPP)):
        f15a = AV / rel15a
        t = f15a.read_text(encoding="utf-8")
        if "step 15a" not in t:
            for old, new in steps15a:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of GPU SIFT's code object check not found once in {f15a.name} (15a)")
                t = t.replace(old, new, 1)
        f15a.write_text(t, encoding="utf-8", newline="")

    # 16a (after 0.4.5). CPU SIFT's keypoints in loop order instead of thread-finish order (STEP16A_SIFT_CPP).
    f16a = AV / "src/aliceVision/feature/sift/SIFT.cpp"
    t = f16a.read_text(encoding="utf-8")
    if "step 16a" not in t:
        for old, new in STEP16A_SIFT_CPP:
            if t.count(old) != 1:
                sys.exit("an anchor of CPU SIFT's keypoint order not found once in SIFT.cpp (16a)")
            t = t.replace(old, new, 1)
    f16a.write_text(t, encoding="utf-8", newline="")

    # 16b (after 0.4.5). The CPU matcher's kd-trees from random_seed on a FLANN that ignores it (STEP16B_*).
    f16b = AV / "src/aliceVision/matching/ArrayMatcher_kdtreeFlann.hpp"
    t = f16b.read_text(encoding="utf-8")
    if "step 16b" not in t:
        nl16b = "\r\n" if "\r\n" in t else "\n"
        for old, new in STEP16B_HPP:
            old, new = old.replace("\n", nl16b), new.replace("\n", nl16b)
            if t.count(old) != 1:
                sys.exit("an anchor of the CPU matcher's kd-tree index not found once in ArrayMatcher_kdtreeFlann.hpp (16b)")
            t = t.replace(old, new, 1)
    f16b.write_text(t, encoding="utf-8", newline="")
    patch(AV / "src/aliceVision/matching/CMakeLists.txt", "# Unit tests" + NL, STEP16B_CMAKE, after=False)

    # 17a (after 0.4.6). The GPUs DepthMap runs on: an integrated GPU beside a discrete one is left out on HIP unless
    #     CHESHIRE_DEPTHMAP_IGPU=1 (STEP17A_*; issue #8). Before 6q, which gives utils.cpp its env.h.
    for rel17a, steps17a in (("src/aliceVision/depthMap/cuda/host/utils.hpp", STEP17A_UTILS_HPP),
                             ("src/aliceVision/depthMap/cuda/host/utils.cpp", STEP17A_UTILS_CPP),
                             ("src/aliceVision/depthMap/computeOnMultiGPUs.cpp", STEP17A_MULTI)):
        f17a = AV / rel17a
        t = f17a.read_text(encoding="utf-8")
        if "step 17a" not in t:
            for old, new in steps17a:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of DepthMap's device choice not found once in {f17a.name} (17a)")
                t = t.replace(old, new, 1)
        f17a.write_text(t, encoding="utf-8", newline="")

    # 10g (after 0.4.0). The image cache evicts by load order instead of clock(), whose millisecond ties made the
    #     texturing read-ahead evict images before their use (most False Door passes decoded each image twice).
    #     CHESHIRE_IMAGES_CACHE_CLOCK=1 for upstream's clock(). After 6c/6d/6o, whose text is around the anchors.
    for f10g, steps10g in ((AV / "src/aliceVision/mvsUtils/ImagesCache.hpp", STEP10G_CACHE_HPP),
                           (AV / "src/aliceVision/mvsUtils/ImagesCache.cpp", STEP10G_CACHE)):
        t = f10g.read_text(encoding="utf-8")
        if "step 10g" not in t:
            for old, new in steps10g:
                if t.count(old) != 1:
                    sys.exit(f"an anchor of the image cache's load order not found once in {f10g.name} (10g)")
                t = t.replace(old, new, 1)
        f10g.write_text(t, encoding="utf-8", newline="")

    # 6q. Every CHESHIRE_* variable is read through cheshire/env.h (hip/compat/include/cheshire/env.h,
    #     copied in step 1): one rule per kind - flag, integer, real, text, isSet - where the ports
    #     and the inline code above had parsed them five ways (a `getenv(X) != nullptr` test turned a
    #     check ON with X=0). The sources call cheshire::env::*; this step adds the #include to every
    #     file of the tree that does, and for an .inc to the file that includes it, since an .inc is
    #     included inside a namespace. Then it refuses a tree that still reads a CHESHIRE_* variable
    #     any other way. The codec libraries (hip/port/cheshireexr, copied into the tree in 6m, and
    #     hip/port/cheshirejpg, built from the checkout in 6r) include <cheshire/env.h>, which resolves
    #     next to bridge.h in AliceVision and to hip/compat/include standalone; both are checked too.
    env_inc = "#include <aliceVision/depthMap/cuda/hip/cheshire/env.h>  // cheshire (step 6q): CHESHIRE_* switches"
    src_root = AV / "src"
    code_ext = {".cpp", ".hpp", ".h", ".cu", ".cuh", ".inc", ".hip"}
    env_dir = (AV / "src/aliceVision/depthMap/cuda/hip/cheshire").as_posix()
    tree_files = {p: p.read_text(encoding="utf-8", errors="surrogateescape")
                  for p in src_root.rglob("*") if p.is_file() and p.suffix in code_ext}

    def env_add_include(path: Path) -> bool:
        t = tree_files[path]
        if "cheshire/env.h" in t:
            return False
        nl_f = "\r\n" if "\r\n" in t else "\n"
        lines = t.split(nl_f)
        at = next((i + 1 for i, l in enumerate(lines) if l.strip() == "#pragma once"), None)
        if at is None:  # before the first #include outside any #if; a classic guard falls back below
            depth = 0
            for i, l in enumerate(lines):
                s = l.strip()
                if s.startswith("#if"):
                    depth += 1
                elif s.startswith("#endif"):
                    depth -= 1
                elif s.startswith("#include") and depth == 0:
                    at = i
                    break
        if at is None:
            at = next(i for i, l in enumerate(lines) if l.strip().startswith("#include"))
        lines.insert(at, env_inc)
        tree_files[path] = nl_f.join(lines)
        path.write_text(tree_files[path], encoding="utf-8", errors="surrogateescape", newline="")
        return True

    env_added = []
    for p, t in list(tree_files.items()):
        if "cheshire::env::" not in t or p.parent.as_posix() == env_dir:
            continue
        targets = [p]
        if p.suffix == ".inc":
            targets = [q for q, u in tree_files.items()
                       if any(l.lstrip().startswith("#include") and p.name in l for l in u.splitlines())]
            if not targets:
                sys.exit(f"step 6q: {p.relative_to(AV)} uses cheshire::env but no file includes it")
        for q in targets:
            if env_add_include(q):
                env_added.append(q.relative_to(AV).as_posix())
    raw_read = re.compile(r'getenv\s*\(\s*"CHESHIRE_')
    left = sorted(p.relative_to(AV).as_posix() for p, t in tree_files.items()
                  if p.parent.as_posix() != env_dir and raw_read.search(t))
    left += sorted(p.relative_to(ROOT).as_posix() for d in ("cheshireexr", "cheshirejpg")
                   for p in (ROOT / "hip/port" / d).iterdir()
                   if p.suffix in code_ext and raw_read.search(p.read_text(encoding="utf-8")))
    if left:
        sys.exit("step 6q: CHESHIRE_* read outside cheshire/env.h in:\n  " + "\n  ".join(left))
    print(f"6q: cheshire/env.h included in {len(env_added)} files; no CHESHIRE_* read bypasses it")

    # 5. regenerate the reviewable patch.
    # CHESHIRE_SKIP_PATCH_EXPORT=1 leaves it alone. The submodule is normally cloned on Windows with
    # autocrlf, so its working tree has CRLF endings while the index has LF; a git diff taken from
    # WSL, where autocrlf is off, then reports every line of every file as changed and the artifact
    # balloons from 180 KB to 123 MB. The Linux build sets this.
    if os.environ.get("CHESHIRE_SKIP_PATCH_EXPORT"):
        print("applied; patch export skipped (CHESHIRE_SKIP_PATCH_EXPORT)")
        return
    subprocess.run(["git", "add", "-N", "src/aliceVision/depthMap/cuda/hip"], cwd=AV, check=True)
    # surrogateescape both ways: some upstream sources are not UTF-8 (a 0xf6 in a Latin-1 comment),
    # and the default decode fails outright on a UTF-8 locale. Windows survived it only because its
    # preferred encoding accepts the byte. This keeps the byte instead of replacing or dropping it.
    diff = subprocess.run(["git", "diff", "--no-color"], cwd=AV, check=True, capture_output=True,
                          text=True, encoding="utf-8", errors="surrogateescape").stdout
    out = ROOT / "patches" / "0002-hip-backend-cmake.patch"
    out.write_text(diff, encoding="utf-8", errors="surrogateescape", newline="\n")
    # The export is a blanket diff of the submodule, so anything edited by hand ends up in it. Step 0
    # resets TRACKED, which makes those safe; a file outside that list keeps whatever was done to it
    # and ships silently. A UVAtlas.cpp profiler reached the patch that way. Name them.
    touched = {l[len("+++ b/"):].strip() for l in diff.splitlines() if l.startswith("+++ b/")}
    generated = ("src/aliceVision/depthMap/cuda/hip", "src/aliceVision/fuseCut/gpu")
    stray = sorted(f for f in touched
                   if f not in TRACKED and not any(f.startswith(g + "/") for g in generated))
    if stray:
        print("  WARNING: in the patch but not reset by step 0, so hand edits persist:")
        for f in stray:
            print(f"    {f}")

    print(f"applied; {len(diff.splitlines())} diff lines -> {out.relative_to(ROOT)}")


def keep_unchanged_times(run) -> None:
    """Run the generator, then give every file under the submodule's src/ (and its CMake files) whose content it left
    as it was its old modification time back. Step 0 checks out every TRACKED file and the steps write them again, so
    without this ninja saw the whole patched tree as new on every build - a six-minute rebuild for a one-line change.
    Now only what a step really changed is rebuilt. A step that stops the run (sys.exit) restores just as well."""
    import hashlib
    roots = [AV / "src", AV / "CMakeLists.txt"]
    before = {}
    for root in roots:
        files = [root] if root.is_file() else (p for p in root.rglob("*") if p.is_file())
        for p in files:
            st = p.stat()
            before[p] = (st.st_mtime_ns, hashlib.sha1(p.read_bytes()).digest())
    try:
        run()
    finally:
        kept = 0
        for p, (mtime, digest) in before.items():
            try:
                st = p.stat()
                if st.st_mtime_ns != mtime and hashlib.sha1(p.read_bytes()).digest() == digest:
                    os.utime(p, ns=(st.st_atime_ns, mtime))
                    kept += 1
            except OSError:
                pass
        print(f"{kept} files the steps rewrote unchanged keep their old modification time")


if __name__ == "__main__":
    keep_unchanged_times(main)
