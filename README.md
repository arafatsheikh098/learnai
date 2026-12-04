# LearnAI: Machine Learning, Deep Learning & AI architectures you can *play* with

**Live site: https://arafatsheikh098.github.io/learnai/**

Three free, beginner-friendly courses with 33 lessons in total. Each idea comes with:

- **plain words** that a 15-year-old can follow,
- **an everyday example** (rickshaw fares, mango ripeness, cricket shots, bKash fraud, Chattogram flats),
- **a live visual** to drag, click and slide, with a 🎯 challenge to solve,
- **a worked example** with small numbers you can check by hand,
- **a quiz** that explains every answer.

Plain HTML, CSS and JavaScript. No frameworks, no build step, no CDNs. It works offline and runs on GitHub Pages as-is.

## Courses

| 📈 Machine Learning | 🧠 Deep Learning |
|---|---|
| 1. What is ML? (mango sorter) | 1. The artificial neuron (tea-stall decision) |
| 2. Data, features & labels | 2. Activation functions + the XOR problem |
| 3. Linear regression (rickshaw fare) | 3. The forward pass, animated |
| 4. Gradient descent | 4. Loss & backpropagation |
| 5. Logistic regression | 5. Train a network live in your browser |
| 6. K-Nearest Neighbours | 6. Optimizers race: SGD vs Momentum vs Adam |
| 7. Decision trees | 7. CNNs: draw a digit, slide a kernel |
| 8. Overfitting & underfitting | 8. RNNs: a network with memory |
| 9. K-Means clustering | 9. Attention & Transformers |
| 10. Evaluating models (confusion matrix, ROC) | 10. Dropout, BatchNorm & friends |

### 🏗️ Architectures: inside ANN, CNN and Transformer

| Track | Lessons |
|---|---|
| **ANN · MLP** | 1. Anatomy of an MLP (shapes + parameter counter) · 2. Neurons as building blocks (universal approximation) · 3. Why deep nets were hard to train (vanishing/exploding, Xavier vs He) |
| **CNN** | 4. Conv arithmetic (stride, padding, output size) · 5. Channels & 3D filters · 6. Pooling & receptive field · 7. LeNet → AlexNet → VGG → ResNet (+ a demo of a plain vs residual network) |
| **Transformer** | 8. Tokens & embeddings (a real BPE tokenizer, English vs Bangla) · 9. Positional encoding · 10. Self-attention, number by number · 11. Inside a Transformer block (clickable, BERT vs GPT) · 12. How GPT writes (temperature, top-k, top-p) · 13. Vision Transformer (ViT) |

Each course also has a searchable **glossary**: 203 terms in all.

## Landing page

- **A real neural network trains live in the hero.** It's a 2-16-16-1 tanh MLP written from scratch in JS. It learns circle → XOR → spiral → moons, and visitors can click to add their own points.
- **A gallery of all 33 lesson playgrounds.** Thumbnails come in light and dark versions, and it can be filtered by course.
- **A social preview card** (`assets/img/og.png`), so shared links look good on Facebook, LinkedIn and WhatsApp.

## Learning helpers

- **🌱 Simple / 🔬 Detailed toggle**: Simple mode keeps the maths hidden. Detailed mode shows the formulas and the deeper notes.
- **Hover definitions**: every dotted word shows a one-line meaning.
- **Progress tracking**: lessons get a ✓ when finished. Progress is saved in your browser (localStorage).
- **"For coders" boxes**: short scikit-learn / PyTorch versions of each idea.
- Dark mode, keyboard navigation (<kbd>←</kbd> <kbd>→</kbd>), a hideable lesson sidebar for distraction-free reading (☰ or <kbd>[</kbd>), mobile layout, reduced-motion support.

## Run locally

```sh
./serve.sh          # http://localhost:4800/
```

(It is just `python3 -m http.server 4800`. Any static server works.)

## Project layout

```
index.html              landing page
assets/css/style.css    design system (callouts, viz frames, quiz, themes)
assets/js/core.js       LearnAI runtime: nav, progress, quiz, tooltips, canvas helpers
ml/  dl/  arch/         one folder per course
  manifest.js           lesson list (order, titles, minutes, optional track)
  index.html            course home
  glossary.html         searchable A–Z glossary
  <lesson>.html         lesson page
  js/<lesson>.js        that lesson's interactive visuals
_template.html          skeleton for new lessons
```

### Adding a lesson
1. Add an entry to `<course>/manifest.js`.
2. Copy `_template.html` to `<course>/<slug>.html` and set `data-lesson="<slug>"`.
3. Put the visual in `<course>/js/<slug>.js`. Use `LearnAI.canvas()` and draw only with the colours it passes in, so dark mode keeps working.

## License

MIT
