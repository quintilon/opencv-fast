# Packed binary ellipse morphology experiment

This standalone C++17 implementation combines thresholding or 0/255 mask loading
with bit packing. It applies exact erosion, dilation, opening or closing using
centered canonical OpenCV ellipse footprints and a neutral constant border.
The outputs are either 0/255 bytes or packed 64-bit rows. The experiment has
its own ABI and build script.

Use a Linux C++17 compiler, Bash, and Python with NumPy and OpenCV 5.1.0.
From this directory, build the shared libraries and compare the complete outputs
against OpenCV for all bundled cases.

```sh
bash build.sh
python verify_binary.py
```

For the standalone guard and undefined-behavior checks, compile
`ellipse_bits.cpp` together with `verify_sanitize.cpp` using AddressSanitizer
and UndefinedBehaviorSanitizer.
