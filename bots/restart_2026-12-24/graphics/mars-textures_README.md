# Mars ground textures from Perseverance raw images (prototype)

Credit line (all images): **NASA/JPL-Caltech** (Mastcam-Z frames: **NASA/JPL-Caltech/ASU**).
Terms: nasa.gov "Images and Media Usage Guidelines" says NASA imagery, including "texture maps ... used in the rendition of
3-dimensional models", is generally not subject to copyright in the US; acknowledge NASA as source; do not imply endorsement;
no NASA insignia/logo. Raw images are unprocessed (colour not calibrated).

Layout: raw/ (18 full-res PNG + metadata.json with sol/camera/url) · out/<set>/ (albedo, albedo_marscolor, height, normal (OpenGL, +Y up), roughness, preview_lit_2x2, info.json) ·
out/contact_sheet.png · src/ (tex.py, albedo_stage.py, depth_stage.py, preview.py) · stereo/ (SGBM experiment).
Run: python3 src/albedo_stage.py && python3 src/depth_stage.py && python3 src/preview.py   (CPU only, numpy/opencv/scipy/onnxruntime; no torch)
Depth model: onnx-community/depth-anything-v2-small (Apache-2.0), in models/ (not for commit).
