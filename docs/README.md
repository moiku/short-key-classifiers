# The page

https://moiku.github.io/short-key-classifiers/ builds a key around the words you type. The search runs in the browser; nothing is sent anywhere.

- `engine.js` is a JavaScript port of `experiments/exp01/engine.cpp`. `node test.mjs "I am not a robot"` checks it against values computed in Python.
- `make_data.py` packs `data/model.bin`: the quadratic model, the features of 10,000 images for the search and of 10,000 others for the accuracy shown, and 60 small MNIST images. All come from the MNIST training files, so the accuracy on the page is not a test-set result.
- The key is chosen by its loss on the search images, not by the accuracy shown. The search stops by the clock, so slow machines find slightly worse keys.
- `curve.txt`: accuracy reached for 132 random English snippets (`curve.mjs`).
- `python3 serve.py` previews the page at http://127.0.0.1:8931/.

The error predictions of the paper are for keys whose characters are all free. They do not describe keys with fixed words.

The key on the opening screen, `SI am not a robotZtB5Oyyt8Ydf}sgen[DvGIF0u -zG~qQH_];ouzP`, was fixed before a single run on the MNIST test images: 9,075 of 10,000 correct (90.75%).
