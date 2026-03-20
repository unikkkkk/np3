import os
import sys
import re
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import spacy
import nltk
from nltk.corpus import stopwords as nltk_stopwords
from stop_words import get_stop_words
import pymorphy3

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

for _pkg, _path in [
    ('punkt_tab', 'tokenizers/punkt_tab'),
    ('stopwords', 'corpora/stopwords'),
]:
    try:
        nltk.data.find(_path)
    except LookupError:
        nltk.download(_pkg, quiet=True)

MORPH  = pymorphy3.MorphAnalyzer(lang='uk')
NLP_UK = spacy.load('uk_core_news_sm')
NLP_EN = spacy.load('en_core_web_sm')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
T2_DIR     = os.path.join(SCRIPT_DIR, 'results', 'task2')
os.makedirs(T2_DIR, exist_ok=True)

_STOP_UA = set(get_stop_words('ukrainian'))
try:
    _STOP_EN = set(nltk_stopwords.words('english'))
except Exception:
    _STOP_EN = set()


# Навчальний корпус відгуків (ресторани та готелі)

SEED_CORPUS = {
    'uk': {
        'positive': [
            # Ресторани
            "Чудовий ресторан! Смачна їжа, приємний інтер'єр та уважний персонал. Рекомендую всім.",
            "Відмінне обслуговування, швидко принесли замовлення. Страви свіжі та смачні. Обов'язково повернусь.",
            "Прекрасне місце для відпочинку. Порції великі, ціни помірні. Шеф-кухар справжній майстер!",
            "Дуже задоволений відвідуванням! Все на найвищому рівні: їжа, сервіс, атмосфера. Відмінно.",
            "Смачна кухня, доброзичливий персонал. Особливо сподобалось десертне меню. Радий рекомендувати!",
            # Готелі
            "Чудовий готель у центрі міста. Номери чисті та комфортні. Сніданок включено - дуже смачний.",
            "Прекрасний відпочинок! Зручне ліжко, тиха кімната. Персонал ввічливий та дуже допоміжний.",
            "Відмінний готель за прийнятною ціною. Є паркінг, швидкий Wi-Fi. Зручне розташування.",
            "Дуже задоволений проживанням. Чисто, затишно, зручно. Обов'язково оберу цей готель знову!",
            "Прекрасне обслуговування на рецепції. Номер просторий, кондиціонер працює добре. Рекомендую.",
        ],
        'negative': [
            # Ресторани
            "Жахливий сервіс! Чекали замовлення більше години. Їжа холодна та несмачна. Більше не повернусь.",
            "Розчарований відвідуванням. Офіціант грубий, страви не відповідають меню. Ціни завищені.",
            "Жахлива якість їжі! Отримав отруєння після відвідування. Антисанітарія очевидна. Недопустимо.",
            "Дуже повільне обслуговування. Офіціанти ігнорують відвідувачів. Їжа пересолена та холодна.",
            "Погана кухня, малі порції за великі гроші. Персонал невихований. Категорично не рекомендую.",
            # Готелі
            "Жахливий готель! Брудні номери, несправний санвузол. Персонал грубий та абсолютно байдужий.",
            "Розчарований якістю готелю. Шум від сусідів всю ніч. Ліжко незручне, білизна брудна.",
            "Поганий сервіс та жахливі умови. Wi-Fi не працює, кондиціонер зламаний. Не варто своїх грошей.",
            "Дуже розчарований! Номер не відповідав фото на сайті. Персонал нечемний та безвідповідальний.",
            "Жахливе розташування, постійний шум вулиці. Брудно, затхло. Ніколи більше не оберу цей готель.",
        ],
        'neutral': [
            "Звичайний ресторан. Нічого особливого, але й не погано. Ціни відповідають якості. Нормально.",
            "Стандартний готель. Є все необхідне для короткого проживання. Ні захоплення, ні розчарування.",
            "Нормально поїв, не більше. Для швидкого обіду підійде, для особливого вечора - ні.",
            "Середня якість готелю. Чисто, але не дуже комфортно. Підійде для ночівлі проїздом.",
            "Ресторан як ресторан. Персонал нейтральний, їжа звичайна. Загалом на трійку з п'яти.",
            "Посередній готель за середньою ціною. Все справно, але враження ніяке. Нейтральне враження.",
            "Середній рівень закладу. Є плюси й мінуси. Загальне враження нейтральне. Нічим не виділяється.",
        ],
    },
    'en': {
        'positive': [
            # Restaurants
            "Excellent restaurant! The food was absolutely delicious and the service was outstanding. Highly recommend!",
            "Amazing dining experience! Fresh ingredients, creative dishes, and very attentive staff. Will definitely return.",
            "Fantastic place! Great atmosphere, reasonable prices, and generous portions. The chef is truly talented.",
            "Very satisfied with our visit! Everything was perfect: food quality, speed of service, and ambiance.",
            "Wonderful food and friendly staff. The dessert menu is exceptional. Best restaurant in the city!",
            # Hotels
            "Wonderful hotel in the city center. Rooms are clean, spacious, and very comfortable. Breakfast was great.",
            "Perfect stay! Comfortable bed, quiet room, and very helpful staff at the front desk. Will book again.",
            "Excellent hotel with great value for money. Free parking, fast Wi-Fi. Loved the convenient location.",
            "Very pleased with my stay. Clean, cozy, and convenient. Will definitely choose this hotel next time.",
            "Great service at check-in. Spacious room, working air conditioning, and a nice view. Highly recommended!",
        ],
        'negative': [
            # Restaurants
            "Terrible service! Waited over an hour for our order. Food was cold and completely tasteless. Never coming back.",
            "Disappointed with this visit. Rude waiter, dishes did not match the menu description. Very overpriced.",
            "Awful food quality! Got food poisoning after eating here. Clear hygiene issues. Completely unacceptable.",
            "Very slow service. Staff ignored customers for long periods. Food was oversalted and served cold.",
            "Poor food, tiny portions for very high prices. Unfriendly and unprofessional staff. Do not recommend.",
            # Hotels
            "Terrible hotel! Dirty rooms and broken plumbing. Rude and completely indifferent staff. Total waste of money.",
            "Disappointed with this hotel. Noisy neighbors all night long. Uncomfortable bed, dirty bed linen.",
            "Poor service and awful conditions. No working WiFi, broken air conditioning. Not worth the price at all.",
            "Very disappointed! Room did not match photos on the website. Staff was rude and completely irresponsible.",
            "Horrible location with constant street noise. Dirty, stuffy, and unpleasant. Will never stay here again.",
        ],
        'neutral': [
            "Average restaurant. Nothing special but not bad either. Prices match the quality provided. Just okay.",
            "Standard hotel. Has everything needed for a short stay. Neither impressed nor disappointed overall.",
            "Had a decent meal, nothing more. Fine for a quick business lunch but not suitable for a special dinner.",
            "Medium quality hotel. Clean enough but not particularly comfortable. Suitable for an overnight transit stop.",
            "Restaurant was just okay. Neutral staff and average food. Would rate it three out of five stars.",
            "Mediocre hotel at an average price. Everything works but leaves no impression. Very neutral experience.",
            "Average establishment with both pros and cons. Overall impression is neutral. Nothing stands out.",
        ],
    },
}

TEST_REVIEWS = [
    {'text': "Неймовірно смачна їжа та приємна атмосфера. Офіціанти дуже уважні та ввічливі.",
     'lang': 'uk', 'expected': 'positive', 'service': 'restaurant'},
    {'text': "Жахливий ресторан! Холодна їжа та грубий персонал. Більше ніколи не повернусь.",
     'lang': 'uk', 'expected': 'negative', 'service': 'restaurant'},
    {'text': "Непоганий ресторан загалом. Нічого особливого, звичайна кухня за звичайною ціною.",
     'lang': 'uk', 'expected': 'neutral',  'service': 'restaurant'},
    {'text': "Чудовий готель! Комфортні номери, відмінний сніданок та привітний персонал.",
     'lang': 'uk', 'expected': 'positive', 'service': 'hotel'},
    {'text': "Брудний номер та жахливий персонал. Дуже розчарований якістю цього готелю.",
     'lang': 'uk', 'expected': 'negative', 'service': 'hotel'},
    {'text': "Готель нормальний, нічого особливого. Підійде для короткої зупинки по дорозі.",
     'lang': 'uk', 'expected': 'neutral',  'service': 'hotel'},
    {'text': "The food was absolutely amazing and the service impeccable. Best meal I have had in years!",
     'lang': 'en', 'expected': 'positive', 'service': 'restaurant'},
    {'text': "Disgusting food, rude staff, and horrible ambiance. Worst dining experience I have ever had.",
     'lang': 'en', 'expected': 'negative', 'service': 'restaurant'},
    {'text': "The restaurant was okay. Nothing extraordinary but served its purpose for a quick lunch.",
     'lang': 'en', 'expected': 'neutral',  'service': 'restaurant'},
    {'text': "Lovely boutique hotel with stunning views and exceptional staff. Highly recommend to everyone!",
     'lang': 'en', 'expected': 'positive', 'service': 'hotel'},
    {'text': "Terrible hotel experience! Broken AC, no hot water, and extremely rude receptionist. Avoid!",
     'lang': 'en', 'expected': 'negative', 'service': 'hotel'},
    {'text': "The hotel was fine for a business trip. Nothing special but adequate for one night stay.",
     'lang': 'en', 'expected': 'neutral',  'service': 'hotel'},
]


# Допоміжні функції

def save_txt(filename, content):
    path = os.path.join(T2_DIR, filename)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    return path


def save_fig(filename, fig):
    path = os.path.join(T2_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Збережено: {filename}')
    return path


def preprocess_uk(text):
    text = re.sub(r'[^\wа-яіїєґА-ЯІЇЄҐ\s]', ' ', text.lower(), flags=re.UNICODE)
    tokens = [t for t in text.split() if len(t) >= 2 and t not in _STOP_UA]
    lemmas = []
    for w in tokens:
        parses = MORPH.parse(w)
        if not parses:
            lemmas.append(w)
            continue
        lemma = parses[0].normal_form
        for p in parses:
            if p.tag.POS == 'NOUN':
                lemma = p.normal_form
                break
        lemmas.append(lemma)
    return ' '.join(lemmas)


def preprocess_en(text):
    doc = NLP_EN(text.lower())
    return ' '.join(
        t.lemma_ for t in doc
        if t.is_alpha and len(t.text) > 2 and not t.is_stop and t.text not in _STOP_EN
    )


def preprocess(text, lang):
    return preprocess_uk(text) if lang == 'uk' else preprocess_en(text)


# Клас SentimentFramework

class SentimentFramework:
    # TF-IDF + косинусна подібність до центроїдів класів

    LABELS   = ['positive', 'negative', 'neutral']
    LABEL_UK = {'positive': 'позитивний', 'negative': 'негативний', 'neutral': 'нейтральний'}

    def __init__(self):
        self.vectorizer_uk = TfidfVectorizer(max_features=300, sublinear_tf=True)
        self.vectorizer_en = TfidfVectorizer(max_features=300, sublinear_tf=True)
        self.centroids_uk  = {}
        self.centroids_en  = {}
        self._corpus_uk    = {}
        self._corpus_en    = {}

    def fit(self, corpus):
        print('Навчання класифікатора...')
        for lang, vec, centroids, store in [
            ('uk', self.vectorizer_uk, self.centroids_uk, self._corpus_uk),
            ('en', self.vectorizer_en, self.centroids_en, self._corpus_en),
        ]:
            all_texts = []
            for label in self.LABELS:
                preprocessed   = [preprocess(t, lang) for t in corpus[lang][label]]
                store[label]   = preprocessed
                all_texts.extend(preprocessed)

            tfidf_matrix = vec.fit_transform(all_texts)

            idx = 0
            for label in self.LABELS:
                count          = len(store[label])
                class_mat      = tfidf_matrix[idx: idx + count]
                centroids[label] = np.asarray(class_mat.mean(axis=0))
                idx += count

    def predict(self, text, lang):
        vec       = self.vectorizer_uk if lang == 'uk' else self.vectorizer_en
        centroids = self.centroids_uk  if lang == 'uk' else self.centroids_en
        text_vec  = vec.transform([preprocess(text, lang)])
        scores = {
            label: float(cosine_similarity(text_vec, centroids[label])[0][0])
            for label in self.LABELS
        }
        best = max(scores, key=scores.get)
        return best, scores[best], scores


# Тестування

def run_classification(framework, test_reviews):
    results = []
    correct = 0

    print(f'\n{"#":<3} {"Мова":<5} {"Сфера":<12} {"Очікувано":<12} {"Визначено":<12} {"Впевн.":<8} OK?')

    for i, review in enumerate(test_reviews, 1):
        predicted, confidence, scores = framework.predict(review['text'], review['lang'])
        is_correct = (predicted == review['expected'])
        if is_correct:
            correct += 1
        status = 'OK' if is_correct else 'ПОМИЛКА'
        print(f'{i:<3} {review["lang"].upper():<5} {review["service"]:<12} '
              f'{review["expected"]:<12} {predicted:<12} {confidence:.4f}   {status}')
        results.append({
            'text':       review['text'][:65] + '...',
            'lang':       review['lang'],
            'service':    review['service'],
            'expected':   review['expected'],
            'predicted':  predicted,
            'confidence': confidence,
            **{f'score_{k}': v for k, v in scores.items()},
            'correct':    is_correct,
        })

    accuracy = correct / len(test_reviews) * 100
    print(f'Точність: {correct}/{len(test_reviews)} = {accuracy:.1f}%')
    return results, accuracy


# Побудова графіків

def plot_confidence(results, filename):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, lang, title in [
        (axes[0], 'uk', 'Впевненість - Українська'),
        (axes[1], 'en', 'Впевненість - Англійська'),
    ]:
        subset = [r for r in results if r['lang'] == lang]
        if not subset:
            continue
        x      = range(len(subset))
        colors = ['#2ecc71' if r['correct'] else '#e74c3c' for r in subset]
        bars   = ax.bar(x, [r['confidence'] for r in subset],
                        color=colors, edgecolor='white', alpha=0.85)
        for bar, r in zip(bars, subset):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    r['predicted'][:3].upper(), ha='center', va='bottom', fontsize=8, fontweight='bold')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Відгук №', fontsize=10)
        ax.set_ylabel('Косинусна подібність', fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([str(i + 1) for i in x])
        ax.set_ylim(0, 1.1)
        ax.grid(True, axis='y', alpha=0.3)
        legend_elements = [Patch(facecolor='#2ecc71', label='Правильно'),
                           Patch(facecolor='#e74c3c', label='Неправильно')]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
    plt.suptitle('Впевненість класифікатора (косинусна подібність)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    save_fig(filename, fig)


def plot_scores(results, filename):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors_map = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#3498db'}
    for ax, lang, title in [
        (axes[0], 'uk', 'Оцінки класів - Українська'),
        (axes[1], 'en', 'Оцінки класів - Англійська'),
    ]:
        subset = [r for r in results if r['lang'] == lang]
        if not subset:
            continue
        x     = np.arange(len(subset))
        width = 0.28
        for i, label in enumerate(['positive', 'negative', 'neutral']):
            values = [r[f'score_{label}'] for r in subset]
            ax.bar(x + i * width, values, width, label=label,
                   color=colors_map[label], alpha=0.85, edgecolor='white')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Відгук №', fontsize=10)
        ax.set_ylabel('Косинусна подібність', fontsize=10)
        ax.set_xticks(x + width)
        ax.set_xticklabels([str(i + 1) for i in range(len(subset))], fontsize=9)
        ax.legend(fontsize=9)
        ax.grid(True, axis='y', alpha=0.3)
    plt.suptitle('Порівняння оцінок класів по відгуках', fontsize=12, fontweight='bold')
    plt.tight_layout()
    save_fig(filename, fig)


def plot_confusion(results, filename):
    labels    = ['positive', 'negative', 'neutral']
    labels_uk = ['позитивний', 'негативний', 'нейтральний']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, lang, lang_title in [(axes[0], 'uk', 'Українська'), (axes[1], 'en', 'Англійська')]:
        subset = [r for r in results if r['lang'] == lang]
        matrix = np.zeros((len(labels), len(labels)), dtype=int)
        for r in subset:
            matrix[labels.index(r['expected']), labels.index(r['predicted'])] += 1
        im = ax.imshow(matrix, cmap='Blues')
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels_uk, fontsize=9)
        ax.set_yticklabels(labels_uk, fontsize=9)
        ax.set_xlabel('Визначено', fontsize=10)
        ax.set_ylabel('Очікувано', fontsize=10)
        ax.set_title(f'Матриця похибок - {lang_title}', fontsize=11, fontweight='bold')
        for i in range(len(labels)):
            for j in range(len(labels)):
                c = 'white' if matrix[i, j] > matrix.max() * 0.5 else 'black'
                ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                        fontsize=13, fontweight='bold', color=c)
        plt.colorbar(im, ax=ax)
    plt.suptitle('Матриця похибок класифікатора', fontsize=12, fontweight='bold')
    plt.tight_layout()
    save_fig(filename, fig)


# Головна функція

def main():
    print('Завдання 2 (варіант 8)')
    print('Сфери: ресторани та готелі  |  Мови: укр., англ.')

    # Навчальний корпус
    print('\nНавчальний корпус:')
    for lang in ['uk', 'en']:
        for label in SentimentFramework.LABELS:
            print(f'  [{lang.upper()}] {label}: {len(SEED_CORPUS[lang][label])} прикладів')

    framework = SentimentFramework()
    framework.fit(SEED_CORPUS)

    # Тестування
    results, accuracy = run_classification(framework, TEST_REVIEWS)

    # Збереження результатів
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(T2_DIR, '01_results.csv'), index=False, encoding='utf-8-sig')
    print('Збережено: 01_results.csv')

    # Графіки
    plot_confidence(results, '03_confidence.png')
    plot_scores(results, '04_scores.png')
    plot_confusion(results, '05_confusion.png')

    print(f'\nЗавдання 2 завершено. Результати збережено у {T2_DIR}')
    print(f'Точність: {accuracy:.1f}%')


if __name__ == '__main__':
    main()
