# Dataset Placeholder

This directory should contain the MIMII dataset audio files.

## Download

Download the MIMII dataset from: https://zenodo.org/record/3384388

## Directory Structure

After downloading, place the audio files so the structure looks like this:

```
data/
├── Pump/
│   ├── normal/
│   │   ├── 00000000.wav
│   │   ├── 00000001.wav
│   │   └── ...
│   └── abnormal/
│       ├── 00000000.wav
│       ├── 00000001.wav
│       └── ...
├── Fan/
│   ├── normal/
│   │   └── ...
│   └── abnormal/
│       └── ...
├── Valve/
│   ├── normal/
│   │   └── ...
│   └── abnormal/
│       └── ...
└── Slider/
    ├── normal/
    │   └── ...
    └── abnormal/
        └── ...
```

### Using multiple machine IDs

If you have data for multiple machine IDs, use the following structure instead:

```
data/
└── Pump/
    ├── id_00/
    │   ├── normal/
    │   │   └── *.wav
    │   └── abnormal/
    │       └── *.wav
    ├── id_02/
    │   ├── normal/
    │   └── abnormal/
    ├── id_04/
    │   └── ...
    └── id_06/
        └── ...
```

Both structures (flat and with IDs) are automatically detected by the data loader.
