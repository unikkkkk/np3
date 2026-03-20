import os
import sys
import re
import csv
import warnings
from collections import Counter

import requests
from bs4 import BeautifulSoup
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pymorphy3
from stop_words import get_stop_words
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords as nltk_stopwords
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import spacy

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

for _pkg, _path in [
    ('punkt_tab',                      'tokenizers/punkt_tab'),
    ('stopwords',                       'corpora/stopwords'),
    ('averaged_perceptron_tagger_eng', 'taggers/averaged_perceptron_tagger_eng'),
]:
    try:
        nltk.data.find(_path)
    except LookupError:
        nltk.download(_pkg, quiet=True)

MORPH  = pymorphy3.MorphAnalyzer(lang='uk')
NLP_UK = spacy.load('uk_core_news_sm')
NLP_EN = spacy.load('en_core_web_sm')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
T1_DIR     = os.path.join(SCRIPT_DIR, 'results', 'task1')
os.makedirs(T1_DIR, exist_ok=True)

HEADERS = {
    'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                   'AppleWebKit/537.36 (KHTML, like Gecko) '
                   'Chrome/120.0.0.0 Safari/537.36'),
}

# Стоп-слова

_STOP_UA = set(get_stop_words('ukrainian'))
try:
    _STOP_EN = set(nltk_stopwords.words('english'))
except Exception:
    _STOP_EN = set()

STOP_UA = _STOP_UA
STOP_EN = _STOP_EN


# Допоміжні функції

def save_fig(filename, fig):
    path = os.path.join(T1_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Збережено графік: {filename}')
    return path


def save_csv(filename, rows, header=None):
    path = os.path.join(T1_DIR, filename)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        if header:
            w.writerow(header)
        w.writerows(rows)
    print(f'Збережено: {filename}')
    return path


def save_txt(filename, content):
    path = os.path.join(T1_DIR, filename)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    return path


# Скрапінг

def scrape_ukrlib(tid):
    url = f'https://www.ukrlib.com.ua/books/printit.php?tid={tid}'
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        soup = BeautifulSoup(r.text, 'html.parser')
        content = soup.find(id='content')
        if content:
            text = content.get_text(separator='\n', strip=True)
            text = re.sub(
                r'([А-ЯІЇЄҐа-яіїєґ])( [А-ЯІЇЄҐа-яіїєґ]){3,}',
                lambda m: m.group(0).replace(' ', ''),
                text,
            )
            return text
    except Exception as e:
        print(f'[!] Помилка ukrlib: {e}')
    return ''


def scrape_wikipedia(article):
    url = f'https://en.wikipedia.org/wiki/{article}'
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        soup = BeautifulSoup(r.text, 'html.parser')
        content = soup.find('div', class_='mw-content-ltr')
        if content:
            paras = content.find_all('p')
            text  = ' '.join(p.get_text() for p in paras if len(p.get_text()) > 50)
            text  = re.sub(r'\[\d+\]', '', text)
            return text
    except Exception as e:
        print(f'[!] Помилка Wikipedia: {e}')
    return ''


# Попередня обробка

def preprocess_uk(text):
    text = re.sub(r'\d+', ' ', text.lower())
    text = re.sub(r'[^\wа-яіїєґА-ЯІЇЄҐ\s]', ' ', text, flags=re.UNICODE)
    tokens = word_tokenize(text, language='russian')
    tokens = [t for t in tokens if re.match(r'^[а-яіїєґ]{2,}$', t) and t not in STOP_UA]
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
        if t.is_alpha and len(t.text) > 2 and not t.is_stop and t.text not in STOP_EN
    )


# Векторизація

def vectorize_tfidf(docs):
    vec = TfidfVectorizer(max_features=500, sublinear_tf=True)
    mat = vec.fit_transform(docs)
    print(f'TF-IDF: {mat.shape[0]} документів × {mat.shape[1]} ознак')
    return mat, vec


def vectorize_bow(docs):
    vec = CountVectorizer(max_features=500)
    mat = vec.fit_transform(docs)
    print(f'BoW: {mat.shape[0]} документів × {mat.shape[1]} ознак')
    return mat, vec


# POS-тегування

def pos_tag_en(text):
    doc    = NLP_EN(text)
    tagged = [(t.text, t.pos_, t.lemma_) for t in doc if t.is_alpha and len(t.text) > 1]
    counts = Counter(pos for _, pos, _ in tagged)
    print(f'[EN] spaCy: {len(tagged)} токенів, топ-5: {counts.most_common(5)}')
    return tagged, counts


def pos_tag_uk(text):
    doc    = NLP_UK(text[:80000])
    tagged = [(t.text, t.pos_, t.lemma_) for t in doc if t.is_alpha and len(t.text) > 1]
    counts = Counter(pos for _, pos, _ in tagged)
    print(f'[UK] spaCy: {len(tagged)} токенів, топ-5: {counts.most_common(5)}')
    return tagged, counts


# Побудова графіків

def _draw_heatmap(ax, labels, mat, title):
    im = ax.imshow(mat, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            c = 'white' if mat[i, j] > 0.6 else 'black'
            ax.text(j, i, f'{mat[i, j]:.2f}', ha='center', va='center', fontsize=8, color=c)
    ax.set_title(title, fontsize=11, fontweight='bold')
    return im


def plot_split_heatmap(names, sim_mat, method_name, filename):
    uk_idx   = [i for i, n in enumerate(names) if n.startswith('uk')]
    en_idx   = [i for i, n in enumerate(names) if n.startswith('en')]
    uk_names = [names[i].replace('uk_', '') for i in uk_idx]
    en_names = [names[i].replace('en_', '') for i in en_idx]
    uk_mat   = sim_mat[np.ix_(uk_idx, uk_idx)]
    en_mat   = sim_mat[np.ix_(en_idx, en_idx)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    im = _draw_heatmap(axes[0], uk_names, uk_mat, f'{method_name} - Українська')
    _draw_heatmap(axes[1], en_names, en_mat, f'{method_name} - Англійська')
    cbar_ax = fig.add_axes([0.15, 0.02, 0.7, 0.03])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Косинусна подібність', labelpad=4)
    plt.suptitle(f'Косинусна подібність сегментів ({method_name})',
                 fontsize=13, fontweight='bold')
    plt.subplots_adjust(left=0.08, right=0.97, top=0.9, bottom=0.18, wspace=0.0)
    save_fig(filename, fig)


def plot_summary_heatmap(summary, pair_labels, method_labels, filename):
    data = np.array(summary)
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(data, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(method_labels)))
    ax.set_yticks(range(len(pair_labels)))
    ax.set_xticklabels(method_labels, fontsize=10)
    ax.set_yticklabels(pair_labels, fontsize=10)
    for i in range(len(pair_labels)):
        for j in range(len(method_labels)):
            c = 'white' if data[i, j] > 0.6 else 'black'
            ax.text(j, i, f'{data[i, j]:.3f}', ha='center', va='center',
                    fontsize=11, fontweight='bold', color=c)
    plt.colorbar(im, ax=ax, label='Косинусна подібність')
    ax.set_title('Порівняння векторних представлень (TF-IDF та BoW)',
                 fontsize=12, fontweight='bold', pad=12)
    plt.tight_layout()
    save_fig(filename, fig)


def plot_tfidf_terms(vec, mat, names, filename):
    feature_names = vec.get_feature_names_out()
    top_n     = 10
    idx_list  = [0, 1, 5, 6]
    sel_names = [names[i] for i in idx_list]
    colors    = ['steelblue', 'cornflowerblue', 'darkorange', 'sandybrown']

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes = axes.flatten()
    for ax, idx, name, color in zip(axes, idx_list, sel_names, colors):
        row     = mat[idx].toarray().flatten()
        top_idx = row.argsort()[-top_n:][::-1]
        terms   = [feature_names[i] for i in top_idx]
        scores  = [row[i]           for i in top_idx]
        ax.barh(terms[::-1], scores[::-1], color=color, edgecolor='white', height=0.7)
        ax.set_title(f'TF-IDF: {name}', fontsize=10, fontweight='bold')
        ax.set_xlabel('Вага', fontsize=9)
        ax.grid(True, axis='x', alpha=0.3)
    plt.suptitle('Топ TF-IDF терміни по сегментах', fontsize=12, fontweight='bold')
    plt.tight_layout()
    save_fig(filename, fig)


def plot_pos_dist(en_counts, uk_counts, filename):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, counts, title, color in [
        (axes[0], en_counts, 'POS-теги - spaCy (англійська)', 'steelblue'),
        (axes[1], uk_counts, 'POS-теги - spaCy (українська)', 'darkorange'),
    ]:
        top  = counts.most_common(12)
        tags = [t for t, _ in top]
        cnts = [c for _, c in top]
        ax.barh(tags[::-1], cnts[::-1], color=color, edgecolor='white', height=0.7)
        for i, cnt in enumerate(cnts[::-1]):
            ax.text(cnt + max(cnts) * 0.01, i, str(cnt), va='center', fontsize=8)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Частота', fontsize=10)
        ax.grid(True, axis='x', alpha=0.3)
        ax.set_xlim(0, max(cnts) * 1.15)
    plt.suptitle('Розподіл POS-тегів', fontsize=12, fontweight='bold')
    plt.tight_layout()
    save_fig(filename, fig)


# POS-іменники vs TF-IDF ключові слова

def get_pos_top_nouns(tagged, top_n=20):
    nouns = [lemma.lower() for _, pos, lemma in tagged
             if pos in ('NOUN', 'PROPN') and len(lemma) > 2]
    return [w for w, _ in Counter(nouns).most_common(top_n)]


def get_tfidf_top_keywords(proc_text, top_n=20):
    if not proc_text.strip():
        return []
    vec = TfidfVectorizer(max_features=1000, sublinear_tf=True)
    mat = vec.fit_transform([proc_text])
    features = vec.get_feature_names_out()
    scores   = mat.toarray().flatten()
    top_idx  = scores.argsort()[::-1][:top_n]
    return [features[i] for i in top_idx if scores[i] > 0]


def analyze_pos_vs_tfidf(en_tagged, uk_tagged, en_proc_full, uk_proc_full, en_counts, uk_counts):
    en_pos_nouns = get_pos_top_nouns(en_tagged, 20)
    uk_pos_nouns = get_pos_top_nouns(uk_tagged, 20)
    en_tfidf_kw  = get_tfidf_top_keywords(en_proc_full, 20)
    uk_tfidf_kw  = get_tfidf_top_keywords(uk_proc_full, 20)

    def jaccard(a, b):
        sa, sb = set(a), set(b)
        return len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0

    en_overlap = sorted(set(en_pos_nouns) & set(en_tfidf_kw))
    uk_overlap = sorted(set(uk_pos_nouns) & set(uk_tfidf_kw))
    en_jacc    = jaccard(en_pos_nouns, en_tfidf_kw)
    uk_jacc    = jaccard(uk_pos_nouns, uk_tfidf_kw)

    def sent_density(counts):
        adj  = counts.get('ADJ',  0)
        adv  = counts.get('ADV',  0)
        noun = counts.get('NOUN', 0) + counts.get('PROPN', 0)
        verb = counts.get('VERB', 0) + counts.get('AUX',   0)
        return (adj + adv) / (noun + verb) if (noun + verb) else 0.0

    en_density = sent_density(en_counts)
    uk_density = sent_density(uk_counts)


    rows = []
    top_n = max(len(en_pos_nouns), len(uk_pos_nouns), len(en_tfidf_kw), len(uk_tfidf_kw))
    for i in range(top_n):
        rows.append([
            en_pos_nouns[i] if i < len(en_pos_nouns) else '',
            en_tfidf_kw[i]  if i < len(en_tfidf_kw)  else '',
            uk_pos_nouns[i] if i < len(uk_pos_nouns) else '',
            uk_tfidf_kw[i]  if i < len(uk_tfidf_kw)  else '',
        ])
    save_csv('06_pos_vs_tfidf.csv', rows,
             header=['EN_POS_noun', 'EN_TFIDF_keyword', 'UK_POS_noun', 'UK_TFIDF_keyword'])

    save_csv('06_pos_metrics.csv', [
        ['EN', f'{en_jacc:.3f}', str(en_overlap), f'{en_density:.3f}'],
        ['UK', f'{uk_jacc:.3f}', str(uk_overlap), f'{uk_density:.3f}'],
    ], header=['lang', 'jaccard', 'overlap', 'sentiment_density'])

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    data_plot = [
        (axes[0, 0], en_pos_nouns[:10], 'EN: топ-10 POS іменників',  'steelblue'),
        (axes[0, 1], en_tfidf_kw[:10],  'EN: топ-10 TF-IDF слів',    'cornflowerblue'),
        (axes[1, 0], uk_pos_nouns[:10], 'UK: топ-10 POS іменників',  'darkorange'),
        (axes[1, 1], uk_tfidf_kw[:10],  'UK: топ-10 TF-IDF слів',    'sandybrown'),
    ]
    for ax, words, title, color in data_plot:
        if not words:
            ax.set_visible(False)
            continue
        ax.barh(range(len(words)), [1] * len(words), color=color, edgecolor='white', height=0.7)
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xticks([])

    plt.suptitle(
        f'POS іменники vs TF-IDF ключові слова  |  '
        f'Jaccard EN={en_jacc:.3f}  UK={uk_jacc:.3f}  |  '
        f'Sentiment density EN={en_density:.3f}  UK={uk_density:.3f}',
        fontsize=10, fontweight='bold'
    )
    plt.tight_layout()
    save_fig('06_pos_vs_tfidf.png', fig)


# Вплив POS-фільтрації на косинусну подібність

def filter_by_pos(text, nlp, pos_set, lang):
    doc    = nlp(text[:80000])
    kept   = [t.text for t in doc if t.is_alpha and t.pos_ in pos_set and len(t.text) > 2]
    filtered = ' '.join(kept)
    return preprocess_uk(filtered) if lang == 'uk' else preprocess_en(filtered)


def halves_cos_sim(proc_text):
    tokens = proc_text.split()
    if len(tokens) < 4:
        return 0.0
    mid = len(tokens) // 2
    h1  = ' '.join(tokens[:mid])
    h2  = ' '.join(tokens[mid:])
    vec = TfidfVectorizer()
    try:
        mat = vec.fit_transform([h1, h2])
        return float(cosine_similarity(mat[0], mat[1])[0][0])
    except Exception:
        return 0.0


def analyze_pos_filtered_similarity(en_text, uk_text, sim_tfidf, names):
    filters = {
        'Без фільтра':    None,
        'Тільки NOUN':    {'NOUN', 'PROPN'},
        'Тільки ADJ+ADV': {'ADJ', 'ADV'},
    }

    rows = []
    for label, pos_set in filters.items():
        for lang, text, nlp in [('UK', uk_text, NLP_UK), ('EN', en_text, NLP_EN)]:
            if pos_set is None:
                i_p1 = names.index('uk_part1' if lang == 'UK' else 'en_part1')
                i_p2 = names.index('uk_part2' if lang == 'UK' else 'en_part2')
                sim  = float(sim_tfidf[i_p1, i_p2])
            else:
                proc = filter_by_pos(text, nlp, pos_set, lang.lower())
                sim  = halves_cos_sim(proc)
            rows.append([lang, label, f'{sim:.4f}'])

    save_csv('07_pos_filtered_sim.csv', rows,
             header=['lang', 'filter', 'cosine_halves'])

    langs  = ['UK', 'EN']
    labels = list(filters.keys())
    x      = np.arange(len(labels))
    width  = 0.35

    uk_vals = [float(r[2]) for r in rows if r[0] == 'UK']
    en_vals = [float(r[2]) for r in rows if r[0] == 'EN']

    fig, ax = plt.subplots(figsize=(10, 5))
    bars_uk = ax.bar(x - width / 2, uk_vals, width, label='Ukrainian',
                     color='darkorange', edgecolor='white', alpha=0.9)
    bars_en = ax.bar(x + width / 2, en_vals, width, label='English',
                     color='steelblue', edgecolor='white', alpha=0.9)
    for bar in bars_uk + bars_en:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f'{h:.3f}', ha='center', va='bottom', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Косинусна подібність (TF-IDF, половини)', fontsize=10)
    ax.set_ylim(0, max(uk_vals + en_vals) * 1.25 + 0.05)
    ax.set_title('Вплив POS-фільтрації на векторну подібність половин тексту',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    save_fig('07_pos_filtered_sim.png', fig)


# Головна функція

def main():
    print('Завдання 1')

    uk_text = scrape_ukrlib(508)
    en_text = scrape_wikipedia('Natural_language_processing')

    if not uk_text:
        print('[!] ukrlib.com.ua недоступний, використовується резервний текст')
        uk_text = ('Мавка вийшла з лісу на галявину де стояв Лукаш. '
                   'Вітер шелестів листям лісових дерев. '
                   'Лісовик сидів під старим дубом і думав. ') * 50
    if not en_text:
        print('[!] Wikipedia недоступна, використовується резервний текст')
        en_text = ('Natural language processing is a subfield of artificial intelligence. '
                   'Machine learning models can process text and extract information. ') * 50

    print(f'Укр. текст: {len(uk_text):,} символів  (ukrlib.com.ua - Леся Українка «Лісова пісня»)')
    print(f'Англ. текст: {len(en_text):,} символів (Wikipedia - Natural language processing)')

    save_txt('00a_uk_text.txt', uk_text)
    save_txt('00b_en_text.txt', en_text)

    mid_uk     = len(uk_text) // 2
    uk_part1   = uk_text[:mid_uk]
    uk_part2   = uk_text[mid_uk:]
    uk_segment = uk_text[:len(uk_text) // 4]
    sents_uk   = sent_tokenize(uk_text, language='russian')
    uk_phrase  = sents_uk[0] if sents_uk else uk_text[:100]

    mid_en     = len(en_text) // 2
    en_part1   = en_text[:mid_en]
    en_part2   = en_text[mid_en:]
    en_segment = en_text[:len(en_text) // 4]
    sents_en   = sent_tokenize(en_text, language='english')
    en_phrase  = sents_en[0] if sents_en else en_text[:100]

    # Формування сегментів
    segs = {
        'uk_full':    uk_text,
        'uk_part1':   uk_part1,
        'uk_part2':   uk_part2,
        'uk_segment': uk_segment,
        'uk_phrase':  uk_phrase,
        'en_full':    en_text,
        'en_part1':   en_part1,
        'en_part2':   en_part2,
        'en_segment': en_segment,
        'en_phrase':  en_phrase,
    }

    segs_proc = {
        name: (preprocess_uk(text) if name.startswith('uk') else preprocess_en(text))
        for name, text in segs.items()
    }
    save_csv('01_preprocessed.csv',
             [[k, v[:200] + '...'] for k, v in segs_proc.items()],
             header=['segment', 'preprocessed_preview'])

    # Векторизація TF-IDF
    print('\nВекторизація TF-IDF...')
    names = list(segs_proc.keys())
    docs  = list(segs_proc.values())
    tfidf_mat, tfidf_vec = vectorize_tfidf(docs)
    sim_tfidf = cosine_similarity(tfidf_mat)

    plot_split_heatmap(names, sim_tfidf, 'TF-IDF', '02a_tfidf_heatmap.png')
    plot_tfidf_terms(tfidf_vec, tfidf_mat, names, '02b_tfidf_terms.png')
    np.savetxt(os.path.join(T1_DIR, '02a_sim_tfidf.csv'), sim_tfidf,
               fmt='%.4f', delimiter=',', header=','.join(names), comments='')
    print('Збережено: 02a_sim_tfidf.csv')

    # Векторизація BoW
    print('\nВекторизація BoW...')
    bow_mat, bow_vec = vectorize_bow(docs)
    sim_bow = cosine_similarity(bow_mat)

    plot_split_heatmap(names, sim_bow, 'BoW', '03a_bow_heatmap.png')
    np.savetxt(os.path.join(T1_DIR, '03a_sim_bow.csv'), sim_bow,
               fmt='%.4f', delimiter=',', header=','.join(names), comments='')
    print('Збережено: 03a_sim_bow.csv')

    # POS-тегування
    print('\nPOS-тегування...')
    en_tagged, en_counts = pos_tag_en(en_text)
    uk_tagged, uk_counts = pos_tag_uk(uk_text)

    def save_pos_csv(filename, tagged, counts):
        path = os.path.join(T1_DIR, filename)
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            cw = csv.writer(f)
            cw.writerow(['token', 'pos', 'lemma'])
            cw.writerows(tagged)
            cw.writerow([])
            cw.writerow(['pos', 'count'])
            cw.writerows(counts.most_common())
        print(f'Збережено: {filename}')

    save_pos_csv('04a_pos_en_spacy.csv', en_tagged, en_counts)
    save_pos_csv('04b_pos_uk_spacy.csv', uk_tagged, uk_counts)
    plot_pos_dist(en_counts, uk_counts, '05_pos_distribution.png')

    # Порівняння векторних уявлень
    i_uk1    = names.index('uk_part1')
    i_uk2    = names.index('uk_part2')
    i_uk_seg = names.index('uk_segment')
    i_uk_phr = names.index('uk_phrase')
    i_uk_ful = names.index('uk_full')
    i_en_ful = names.index('en_full')
    i_en1    = names.index('en_part1')
    i_en2    = names.index('en_part2')
    i_en_seg = names.index('en_segment')
    i_en_phr = names.index('en_phrase')

    pairs_31 = [
        ('Текст сам із собою (baseline)', i_uk_ful, i_uk_ful, i_en_ful, i_en_ful),
        ('Дві половини тексту',           i_uk1,    i_uk2,    i_en1,    i_en2),
        ('Сегмент (25%) vs Повний',       i_uk_seg, i_uk_ful, i_en_seg, i_en_ful),
        ('Фраза vs Повний текст',         i_uk_phr, i_uk_ful, i_en_phr, i_en_ful),
        ('Крос-лінгвальне (UK vs EN)',    i_uk_ful, i_en_ful, i_uk_ful, i_en_ful),
    ]

    pair_labels   = [p[0] for p in pairs_31]
    method_labels = ['TF-IDF UK', 'TF-IDF EN', 'BoW UK', 'BoW EN']

    summary  = []
    rows_31  = []
    for label, uk_ia, uk_ib, en_ia, en_ib in pairs_31:
        t_uk = float(sim_tfidf[uk_ia, uk_ib])
        t_en = float(sim_tfidf[en_ia, en_ib])
        b_uk = float(sim_bow[uk_ia, uk_ib])
        b_en = float(sim_bow[en_ia, en_ib])
        summary.append([t_uk, t_en, b_uk, b_en])
        rows_31.append([label, f'{t_uk:.4f}', f'{t_en:.4f}', f'{b_uk:.4f}', f'{b_en:.4f}'])

    save_csv('06_comparisons.csv', rows_31,
             header=['pair', 'tfidf_uk', 'tfidf_en', 'bow_uk', 'bow_en'])
    plot_summary_heatmap(summary, pair_labels, method_labels, '06_summary.png')

    # POS-іменники vs TF-IDF ключові слова
    analyze_pos_vs_tfidf(
        en_tagged, uk_tagged,
        segs_proc['en_full'], segs_proc['uk_full'],
        en_counts, uk_counts,
    )

    # Вплив POS-фільтрації
    analyze_pos_filtered_similarity(en_text, uk_text, sim_tfidf, names)

    print(f'\nЗавдання 1 завершено. Результати збережено у {T1_DIR}')


if __name__ == '__main__':
    main()
