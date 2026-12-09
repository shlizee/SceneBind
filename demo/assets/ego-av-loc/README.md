# Ego-AV-Loc demo media

These noncommercial research examples use frames and audio from
[EPIC-KITCHENS-100](https://epic-kitchens.github.io/2023#download) by
Dima Damen, Hazel Doughty, Giovanni Maria Farinella, Antonino Furnari,
Jian Ma, Evangelos Kazakos, Davide Moltisanti, Jonathan Munro, Toby Perrett,
Will Price, and Michael Wray. The EPIC-KITCHENS project publishes these
recordings under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
The code license applies to the SceneBind implementation.

The [Ego-AV-Loc benchmark](https://github.com/WikiChao/Ego-AV-Loc) supplies
the annotated frame indexes. SceneBind Figure 5 uses the stovetop frame.

| Preset | EPIC-KITCHENS video | Frame |
| --- | --- | --- |
| Stovetop · Paper Fig. 5 | `P03_104` | 1828 |
| Stirring a pan | `P33_105` | 65956 |
| Washing a lid | `P34_104` | 10580 |

The JPEGs are extracted frames. The WAVs are excerpts of the corresponding
recordings, resampled to 32 kHz stereo PCM. The `-window.wav` files are
two-second previews at the scoring offsets in [examples.json](examples.json).
