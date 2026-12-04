import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    #task3

    feature_vector = np.asarray(feature_vector)
    target_vector = np.asarray(target_vector, dtype=float)
    order = np.argsort(feature_vector, kind="mergesort")
    feature_sorted = feature_vector[order]
    target_sorted = target_vector[order]

    distinct = feature_sorted[:-1] != feature_sorted[1:]
    if not np.any(distinct):
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            None,
            None,
        )

    thresholds = ((feature_sorted[:-1] + feature_sorted[1:]) / 2.0)[distinct]
    n_objects = feature_sorted.size

    left_size = np.arange(1, n_objects, dtype=float)
    right_size = n_objects - left_size

    positive_before = np.cumsum(target_sorted, dtype=float)[:-1]
    positive_after = np.sum(target_sorted, dtype=float) - positive_before
    negative_before = left_size - positive_before
    negative_after = right_size - positive_after

    gini_left = 1.0 - (positive_before / left_size) ** 2 - (
        negative_before / left_size
    ) ** 2
    gini_right = 1.0 - (positive_after / right_size) ** 2 - (
        negative_after / right_size
    ) ** 2
    ginis = -(left_size / n_objects) * gini_left - (
        right_size / n_objects
    ) * gini_right
    ginis = ginis[distinct]

    best_index = int(np.argmax(ginis))
    return thresholds, ginis, thresholds[best_index], ginis[best_index]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def get_params(self, deep=True):
        return {
            "feature_types": self._feature_types,
            "max_depth": self._max_depth,
            "min_samples_split": self._min_samples_split,
            "min_samples_leaf": self._min_samples_leaf,
        }

    def set_params(self, **params):
        if "feature_types" in params:
            self._feature_types = params["feature_types"]
        if "max_depth" in params:
            self._max_depth = params["max_depth"]
        if "min_samples_split" in params:
            self._min_samples_split = params["min_samples_split"]
        if "min_samples_leaf" in params:
            self._min_samples_leaf = params["min_samples_leaf"]
        return self

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if self._max_depth is not None and depth >= self._max_depth:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        if self._min_samples_split is not None and len(sub_y) < self._min_samples_split:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    current_click = clicks.get(key, 0)
                    ratio[key] = current_click / current_count
                sorted_categories = list(
                    map(
                        lambda x: x[0],
                        sorted(ratio.items(), key=lambda x: (x[1], x[0])),
                    )
                )
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array(
                    list(map(lambda x: categories_map[x], sub_X[:, feature]))
                )
            else:
                raise ValueError

            if np.all(feature_vector == feature_vector[0]):
                continue

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)
            if thresholds.size == 0:
                continue

            if self._min_samples_leaf is not None:
                left_sizes = np.sum(feature_vector[:, None] < thresholds[None, :], axis=0)
                right_sizes = sub_y.size - left_sizes
                valid = (
                    (left_sizes >= self._min_samples_leaf)
                    & (right_sizes >= self._min_samples_leaf)
                )
                if not np.any(valid):
                    continue
                thresholds = thresholds[valid]
                ginis = ginis[valid]

            best_index = int(np.argmax(ginis))
            threshold, gini = thresholds[best_index], ginis[best_index]
            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(
            sub_X[np.logical_not(split)],
            sub_y[np.logical_not(split)],
            node["right_child"],
            depth + 1,
        )

    def _predict_node(self, x, node):
        #task6
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            go_left = x[feature] < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]

        next_node = node["left_child"] if go_left else node["right_child"]
        return self._predict_node(x, next_node)

    def fit(self, X, y):
        self._tree = {}
        self.classes_ = np.unique(y)
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
