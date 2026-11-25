/* Deep Learning course manifest. Lesson order = sidebar order. slug = file name (dl/<slug>.html). */
window.COURSES = window.COURSES || {};
window.COURSES.dl = {
  id: "dl",
  title: "Deep Learning",
  emoji: "🧠",
  accent: "#6d4fd6",
  blurb: "Build intuition for neural networks — neurons, backprop, training, CNNs, RNNs and the attention behind modern AI.",
  lessons: [
    { slug: "neuron",              emoji: "⚡", minutes: 9,  title: "The Artificial Neuron",         summary: "Weights, bias and a decision" },
    { slug: "activation-functions",emoji: "〰️", minutes: 10, title: "Activation Functions",          summary: "Why networks need bends, not just lines" },
    { slug: "forward-pass",        emoji: "➡️", minutes: 10, title: "The Forward Pass",              summary: "Watch numbers flow through a network" },
    { slug: "backpropagation",     emoji: "↩️", minutes: 14, title: "Loss & Backpropagation",        summary: "Passing the blame backwards" },
    { slug: "training-live",       emoji: "🏋️", minutes: 12, title: "Train a Network Live",          summary: "Watch a network learn in your browser" },
    { slug: "optimizers",          emoji: "🏎️", minutes: 11, title: "Optimizers: SGD, Momentum, Adam",summary: "Smarter ways to walk downhill" },
    { slug: "cnn",                 emoji: "🖼️", minutes: 13, title: "Convolutional Networks (CNNs)", summary: "How computers see pictures" },
    { slug: "rnn",                 emoji: "🔁", minutes: 11, title: "Recurrent Networks (RNNs)",     summary: "Networks with a memory" },
    { slug: "attention",           emoji: "🔦", minutes: 14, title: "Attention & Transformers",      summary: "The idea behind ChatGPT-style models" },
    { slug: "regularization",      emoji: "🛡️", minutes: 11, title: "Dropout, BatchNorm & Friends",  summary: "Stop the network from memorising" },
  ],
};
