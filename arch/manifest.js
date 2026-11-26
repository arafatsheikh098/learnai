/* Architectures course manifest. Lesson order = sidebar order; `track` groups lessons. slug = file name (arch/<slug>.html). */
window.COURSES = window.COURSES || {};
window.COURSES.arch = {
  id: "arch",
  title: "Architectures",
  emoji: "🏗️",
  accent: "#c43d6b",
  blurb: "Open up the models behind modern AI. Follow one input through an MLP, a CNN and a Transformer, and see its shape and meaning at every block.",
  lessons: [
    { track: "ANN · MLP",   slug: "mlp-anatomy",             emoji: "🧱", minutes: 11, title: "Anatomy of an MLP",                  summary: "Layers, shapes and counting every weight" },
    { track: "ANN · MLP",   slug: "universal-approximation", emoji: "〽️", minutes: 11, title: "Neurons as Building Blocks",         summary: "How enough bends can draw any curve" },
    { track: "ANN · MLP",   slug: "deep-training",           emoji: "🧯", minutes: 12, title: "Why Deep Nets Were Hard to Train",   summary: "Vanishing, exploding and good initialisation" },
    { track: "CNN",         slug: "conv-arithmetic",         emoji: "📐", minutes: 11, title: "Conv Arithmetic",                    summary: "Kernel, stride, padding and the output size" },
    { track: "CNN",         slug: "channels-filters",        emoji: "🎨", minutes: 12, title: "Channels & 3D Filters",              summary: "Colour images in, stacks of feature maps out" },
    { track: "CNN",         slug: "receptive-field",         emoji: "🔭", minutes: 11, title: "Pooling & Receptive Field",          summary: "How deep neurons come to see the whole picture" },
    { track: "CNN",         slug: "cnn-architectures",       emoji: "🏛️", minutes: 14, title: "LeNet → AlexNet → VGG → ResNet",     summary: "Famous CNNs and the skip connection" },
    { track: "Transformer", slug: "tokens-embeddings",       emoji: "🔤", minutes: 12, title: "Tokens & Embeddings",                summary: "Turning text into numbers a model can use" },
    { track: "Transformer", slug: "positional-encoding",     emoji: "🌊", minutes: 10, title: "Positional Encoding",                summary: "How a Transformer knows word order" },
    { track: "Transformer", slug: "self-attention-math",     emoji: "🧮", minutes: 15, title: "Self-Attention, Number by Number",   summary: "Q, K, V and softmax with real matrices" },
    { track: "Transformer", slug: "transformer-block",       emoji: "🏗️", minutes: 14, title: "Inside a Transformer Block",         summary: "Attention, add & norm, feed-forward, and the full stack" },
    { track: "Transformer", slug: "gpt-generation",          emoji: "✍️", minutes: 12, title: "How GPT Writes",                     summary: "Causal masks, logits, temperature and top-k" },
    { track: "Transformer", slug: "vision-transformer",      emoji: "🧩", minutes: 11, title: "Vision Transformer (ViT)",           summary: "Images as a sentence of patches" },
  ],
};
