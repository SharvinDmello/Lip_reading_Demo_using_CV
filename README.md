# Live Lip Reading

`live.py` watches your mouth through the camera and writes what you say. It uses no audio, so you can also mouth words silently.

```bash
./setup.sh                    # once: creates .venv, downloads about 1.2 GB of weights
.venv/bin/python live.py
```

Face the camera straight on, with light on your face rather than behind you, and speak a full sentence. The top bar tells you if the camera is too slow (too dark) or you are too far away. Reading starts when your lips move and ends when they stop for about a second. Yellow text is a running guess, white text is the final result.

| Key | Action |
|---|---|
| SPACE | start or stop a sentence by hand |
| + / - | more or less sensitive to lip movement |
| c | clear the text |
| q | quit |

To run a file through the same pipeline: `.venv/bin/python live.py --video clip.mp4`

How it works: MediaPipe finds the face, the mouth is aligned and cropped to 96x96 at 25 fps, and a pretrained [Auto-AVSR](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages) model with a language model turns the clip into text.

Limits:

- English only. The authors report 19.1% word error rate on LRS3 (TED talks). On our own test of six speakers, some badly lit or side-on, it got about 29% of words wrong: roughly 12% for a clear, well-lit speaker and 80% for the worst one.
- Many sounds look the same on the lips (p/b/m, f/v), so wrong but similar-looking words are normal. Full sentences work better than single words.
- The model code in `lipread/espnet` is Apache 2.0, taken by way of [Chaplin](https://github.com/amanvirparhar/chaplin) (MIT). The weights were trained on LRS3, so check the licence terms in the Auto-AVSR repository before any commercial use.

## Ideas for improvement

Roughly in order of how much they are likely to help. None of these are done yet.

1. **Train on your own face.** Record a few hundred sentences with known text and fine-tune the model on them. This is probably the biggest gain for a single user, but it likely needs a GPU with more than 4 GB of memory.
2. **Use a better LLM to fix the text.** An LLM can use context to repair words that look alike on the lips ("placed my men" -> "placed my bet").
   - A small one is not enough: `llama3.2:3b` made results slightly worse in our test (29.4% -> 30.2% wrong words), because it also changed correct words.
   - Try a larger model, either on a bigger GPU or through an online API. An API would send your text to another company, so it should be optional.
   - Give it the top 5 guesses from the beam search instead of only the best one, so it chooses between things the lips could really have said.
3. **Use a newer lip-reading model.** [VALLR](https://github.com/MarshallT-99/VALLR) reports 18.7% word errors on LRS3, against 19.1% for the model used here. We have not checked whether its weights can be downloaded.
4. **Handle bad light and side views.** The worst speaker in our test was badly lit (84% wrong words). Simple brightness correction did not help, so this needs training on dark and side-on video.
5. **Add your own vocabulary.** Boost names and words you use often during the beam search.
6. **Add sound when it is available.** Auto-AVSR also has an audio-visual model (0.9% word errors on LRS3). It would no longer be pure lip reading, but it would help in noisy places.
7. **Make it faster.** Most of the time goes into the beam search. Caching or a smaller decoder would shorten the wait after each sentence.
8. **Support other languages.** The Auto-AVSR authors also publish models for languages such as Spanish, Portuguese and French, with higher error rates (about 45-59%).

Measure every change on several speakers. A change that helps one clip often does nothing for the others.
