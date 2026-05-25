import streamlit as st
import pandas as pd
import numpy as np
import pickle
import random

# ── Sayfa ayarları ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide",
)

# ── Veri yükle ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    full_df = pd.read_csv('C:/Users/abdul/Desktop/cinematch/data/full_movies_processed.csv')
    cosine_sim = np.load('C:/Users/abdul/Desktop/cinematch/data/cosine_sim.npy')
    with open('C:/Users/abdul/Desktop/cinematch/data/predicted_df.pkl', 'rb') as f:
        predicted_df = pickle.load(f)
    return full_df, cosine_sim, predicted_df

full_df, cosine_sim, predicted_df = load_data()
indices = pd.Series(full_df.index, index=full_df['title'])

TMDB_BASE = "https://image.tmdb.org/t/p/w300"
PLACEHOLDER = "https://via.placeholder.com/150x225?text=No+Poster"

# ── Yardımcı fonksiyonlar ────────────────────────────────────────────────────
def get_poster(poster_path):
    if poster_path and str(poster_path) not in ('nan', '', 'None'):
        return f"{TMDB_BASE}{poster_path}"
    return PLACEHOLDER


def get_content_similar(title, n=200):
    """Verilen filme içerik bazlı en benzer n filmi döndürür."""
    idx = indices[title]
    sim_scores = sorted(
        enumerate(cosine_sim[idx]),
        key=lambda x: x[1],
        reverse=True
    )[1:n + 1]
    movie_indices   = [x[0] for x in sim_scores]
    similarity_scores = [x[1] for x in sim_scores]
    candidates = full_df.iloc[movie_indices][
        ['title', 'movieId', 'genres', 'poster_path']
    ].copy()
    candidates['similarity'] = similarity_scores
    return candidates


def build_temp_cf_scores(candidates, user_ratings: dict):
    """
    Kullanıcının verdiği puanları kullanarak geçici bir CF skoru hesaplar.
    predicted_df'te kayıtlı kullanıcı skorları yerine, kullanıcının
    girdiği puanlardan ağırlıklı ortalama türetir.

    Mantık:
      - Kullanıcının puanladığı filmlerin cosine_sim satırlarından
        aday filmlere olan benzerlikleri alınır.
      - Her aday için: sum(rating_i * sim(aday, film_i)) / sum(sim)
    """
    cf_scores = []
    rated_indices = []
    rated_values  = []

    for title, rating in user_ratings.items():
        if title in indices.index:
            rated_indices.append(indices[title])
            rated_values.append(rating)

    for movie_id in candidates['movieId']:
        # predicted_df'te varsa onu kullan (eğer model eğitilmişse)
        # yoksa kendi hesaplamamızı yap
        row_mask = full_df['movieId'] == movie_id
        if not row_mask.any():
            cf_scores.append(3.0)
            continue

        cand_idx = full_df[row_mask].index[0]

        if rated_indices:
            sims   = np.array([cosine_sim[cand_idx][ri] for ri in rated_indices])
            values = np.array(rated_values, dtype=float)
            denom  = sims.sum()
            score  = (sims * values).sum() / denom if denom > 0 else 3.0
        else:
            score = 3.0

        cf_scores.append(float(np.clip(score, 1.0, 5.0)))

    return cf_scores


def hybrid_recommendations(user_ratings: dict, base_title: str, n=10):
    """
    Kullanıcının puanlarından ve seçilen baz filmden hybrid öneri üretir.
    user_id parametresi artık yok — kullanıcı kendisi puanlar.
    """
    candidates = get_content_similar(base_title, n=200)

    # Zaten puanlanmış filmleri listeden çıkar
    rated_titles = set(user_ratings.keys())
    candidates = candidates[~candidates['title'].isin(rated_titles)]

    # CF skorları
    candidates = candidates.copy()
    candidates['cf_score'] = build_temp_cf_scores(candidates, user_ratings)

    # Normalize et ve hybrid skoru hesapla
    candidates['cf_score_norm'] = candidates['cf_score'] / 5.0
    candidates['hybrid_score'] = (
        0.4 * candidates['similarity'] +
        0.6 * candidates['cf_score_norm']
    )

    return candidates.sort_values('hybrid_score', ascending=False).head(n)


def sample_movies_for_rating(n=12):
    """
    Kullanıcıya puanlaması için popüler/çeşitli filmler öner.
    Mümkünse farklı türlerden seçim yap.
    """
    if 'genres' in full_df.columns:
        try:
            # Her türden en az 1-2 film al
            genre_sample = (
                full_df.dropna(subset=['genres'])
                .groupby('genres', group_keys=False)
                .apply(lambda x: x.sample(min(2, len(x))))
            )
            pool = genre_sample['title'].tolist()
            if len(pool) >= n:
                return random.sample(pool, n)
        except Exception:
            pass
    return full_df['title'].sample(n).tolist()


# ── Session state başlat ─────────────────────────────────────────────────────
if 'step' not in st.session_state:
    st.session_state.step = 'rate'          # 'rate' | 'recommend'

if 'sample_movies' not in st.session_state:
    st.session_state.sample_movies = sample_movies_for_rating(12)

if 'user_ratings' not in st.session_state:
    st.session_state.user_ratings = {}

if 'recommendations' not in st.session_state:
    st.session_state.recommendations = None

if 'base_title' not in st.session_state:
    st.session_state.base_title = None

# ── Başlık ───────────────────────────────────────────────────────────────────
st.title("🎬 CineMatch")
st.caption("Kişiselleştirilmiş Film Öneri Sistemi")
st.markdown("---")

# ════════════════════════════════════════════════════════════════════════════
# ADIM 1 — Film puanlama ekranı
# ════════════════════════════════════════════════════════════════════════════
if st.session_state.step == 'rate':

    st.subheader("Aşağıdaki filmleri puanla")
    st.caption("Ne kadar çok film puanlarsan, öneriler o kadar isabetli olur. "
               "Hiç izlemediklerini atlayabilirsin.")

    ratings_input = {}

    cols_per_row = 3
    movies = st.session_state.sample_movies
    rows = [movies[i:i + cols_per_row] for i in range(0, len(movies), cols_per_row)]

    for row in rows:
        cols = st.columns(cols_per_row)
        for col, movie in zip(cols, row):
            with col:
                # Poster
                mask = full_df['title'] == movie
                if mask.any():
                    poster_path = full_df[mask].iloc[0].get('poster_path', None)
                    poster_url  = get_poster(poster_path)
                else:
                    poster_url = PLACEHOLDER

                st.image(poster_url, use_container_width=True)
                st.markdown(f"**{movie}**")

                rating = st.radio(
                    label=movie,
                    options=["—", "1 ★", "2 ★★", "3 ★★★", "4 ★★★★", "5 ★★★★★"],
                    index=0,
                    horizontal=True,
                    key=f"rating_{movie}",
                    label_visibility="collapsed",
                )
                if rating != "—":
                    ratings_input[movie] = int(rating[0])

    st.markdown("---")

    col_refresh, col_go = st.columns([1, 2])

    with col_refresh:
        if st.button("🔄 Farklı filmler göster"):
            st.session_state.sample_movies = sample_movies_for_rating(12)
            st.rerun()

    with col_go:
        rated_count = len(ratings_input)
        btn_label   = f"Öneri Getir ({rated_count} film puanlandı)"
        disabled    = rated_count == 0

        if st.button(btn_label, type="primary", disabled=disabled):
            st.session_state.user_ratings = ratings_input

            # En yüksek puanlı film baz alınır; eşitlik varsa rastgele seç
            max_score  = max(ratings_input.values())
            top_movies = [t for t, r in ratings_input.items() if r == max_score]
            base_title = random.choice(top_movies)

            # base_title indekste var mı kontrol et
            if base_title not in indices.index:
                st.error(f"'{base_title}' filmi veritabanında bulunamadı.")
                st.stop()

            st.session_state.base_title     = base_title
            st.session_state.recommendations = hybrid_recommendations(
                user_ratings=ratings_input,
                base_title=base_title,
                n=10,
            )
            st.session_state.step = 'recommend'
            st.rerun()

# ════════════════════════════════════════════════════════════════════════════
# ADIM 2 — Öneri ekranı
# ════════════════════════════════════════════════════════════════════════════
elif st.session_state.step == 'recommend':

    recs       = st.session_state.recommendations
    base_title = st.session_state.base_title
    ratings    = st.session_state.user_ratings

    st.subheader("Sana Özel Öneriler")
    st.caption(
        f"**{base_title}** baz alınarak ve {len(ratings)} film puanın "
        "değerlendirilerek oluşturuldu."
    )
    st.markdown("---")

    if recs is None or recs.empty:
        st.warning("Öneri üretilemedi. Lütfen daha fazla film puanla.")
    else:
        cols_per_row = 5
        rec_list = list(recs.iterrows())
        rows = [rec_list[i:i + cols_per_row] for i in range(0, len(rec_list), cols_per_row)]

        for row in rows:
            cols = st.columns(cols_per_row)
            for col, (_, film) in zip(cols, row):
                with col:
                    st.image(get_poster(film['poster_path']), use_container_width=True)
                    st.markdown(f"**{film['title']}**")
                    st.caption(f"Skor: {film['hybrid_score']:.2f}")
                    st.caption(f"Benzerlik: {film['similarity']:.2f}")
                    st.caption(f"CF: {film['cf_score']:.2f}")

    st.markdown("---")

    col_back, col_new = st.columns(2)

    with col_back:
        if st.button("◀ Puanlamaya Dön"):
            st.session_state.step = 'rate'
            st.rerun()

    with col_new:
        if st.button("🔄 Yeni Öneri Üret", type="primary"):
            # Aynı puanlarla farklı base_title dene
            max_score  = max(st.session_state.user_ratings.values())
            top_movies = [
                t for t, r in st.session_state.user_ratings.items()
                if r == max_score and t in indices.index
            ]
            # Bir önceki base_title'ı hariç tut (varsa)
            alternatives = [t for t in top_movies if t != st.session_state.base_title]
            new_base = random.choice(alternatives) if alternatives else random.choice(top_movies)

            st.session_state.base_title = new_base
            st.session_state.recommendations = hybrid_recommendations(
                user_ratings=st.session_state.user_ratings,
                base_title=new_base,
                n=10,
            )
            st.rerun()