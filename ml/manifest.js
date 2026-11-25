/* Machine Learning course manifest. Lesson order = sidebar order. slug = file name (ml/<slug>.html). */
window.COURSES = window.COURSES || {};
window.COURSES.ml = {
  id: "ml",
  title: "Machine Learning",
  emoji: "📈",
  accent: "#0f8a7e",
  blurb: "Teach computers to learn patterns from data — from drawing a line through points to grouping, classifying and judging models.",
  lessons: [
    { slug: "what-is-ml",          emoji: "🥭", minutes: 8,  title: "What is Machine Learning?",     summary: "Rules vs learning from examples" },
    { slug: "data-features-labels",emoji: "🧾", minutes: 9,  title: "Data, Features & Labels",       summary: "How a spreadsheet becomes points in space" },
    { slug: "linear-regression",   emoji: "🛺", minutes: 12, title: "Linear Regression",             summary: "Predict a number by fitting a line" },
    { slug: "gradient-descent",    emoji: "⛰️", minutes: 12, title: "Gradient Descent",              summary: "Walking downhill to the best answer" },
    { slug: "logistic-regression", emoji: "🎓", minutes: 11, title: "Logistic Regression",           summary: "Predict yes/no with a probability" },
    { slug: "knn",                 emoji: "🏘️", minutes: 9,  title: "K-Nearest Neighbours",          summary: "You are like your closest neighbours" },
    { slug: "decision-trees",      emoji: "🌳", minutes: 12, title: "Decision Trees",                summary: "A game of smart yes/no questions" },
    { slug: "overfitting",         emoji: "🎯", minutes: 11, title: "Overfitting & Underfitting",    summary: "Memorising vs actually learning" },
    { slug: "kmeans",              emoji: "🧲", minutes: 10, title: "K-Means Clustering",            summary: "Find groups without any labels" },
    { slug: "evaluating-models",   emoji: "🩺", minutes: 13, title: "Evaluating Models",             summary: "Accuracy, precision, recall and ROC" },
  ],
};
