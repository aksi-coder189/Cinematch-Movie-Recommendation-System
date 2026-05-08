import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Plotly global font fix ───────────────────────────────────────────────────
PLOT_FONT = dict(family="Georgia, serif", size=13, color="#2A2A2A")
GRID_COLOR = "#D8D0C8"

def base_layout(height=400, title_size=15, extra=None):
    layout = dict(
        plot_bgcolor="rgba(255,255,255,0.88)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT,
        height=height,
        margin=dict(l=12, r=20, t=44, b=20),
        title_font=dict(size=title_size, color="#1A1A1A", family="Georgia, serif"),
    )
    if extra:
        layout.update(extra)
    return layout

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700&family=Source+Sans+3:wght@300;400;600&display=swap');

    .stApp { background-color: #EDE8E2; font-family: 'Source Sans 3', sans-serif; }

    /* ── Sidebar dark theme ── */
    [data-testid="stSidebar"] { background-color: #242424; }
    [data-testid="stSidebar"] * { color: #E0D8CE !important; }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label {
        color: #B8A890 !important;
        font-size: 0.82rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }

    /* ── Main content labels & text ── */
    label, .stSlider label, .stSelectbox label {
        color: #1A1A1A !important;
        font-weight: 600 !important;
    }
    .stMarkdown, p { color: #1A1A1A; }

    /* ── Selectbox / dropdown — main content area ── */
    /* Closed state: the visible selected value */
    [data-testid="stMain"] [data-baseweb="select"] > div:first-child,
    [data-testid="stMain"] [data-baseweb="select"] [data-testid="stMarkdownContainer"],
    [data-testid="stMain"] [data-baseweb="select"] span,
    [data-testid="stMain"] [data-baseweb="select"] div {
        color: #1A1A1A !important;
        background-color: #FFFFFF !important;
    }
    /* The input box background */
    [data-testid="stMain"] [data-baseweb="select"] {
        background-color: #FFFFFF !important;
    }
    /* Dropdown open — the popover list */
    [data-baseweb="popover"] [role="listbox"],
    [data-baseweb="popover"] [role="option"],
    [data-baseweb="popover"] ul,
    [data-baseweb="popover"] li {
        background-color: #FFFFFF !important;
        color: #1A1A1A !important;
    }
    /* Hovered option */
    [data-baseweb="popover"] [role="option"]:hover,
    [data-baseweb="menu"] [role="option"]:hover {
        background-color: #F0E8E0 !important;
        color: #1A1A1A !important;
    }
    /* Selected option highlight */
    [data-baseweb="popover"] [aria-selected="true"],
    [data-baseweb="menu"] [aria-selected="true"] {
        background-color: #EDE8E2 !important;
        color: #C8503A !important;
    }
    /* The chevron / arrow icon color */
    [data-testid="stMain"] [data-baseweb="select"] svg { fill: #1A1A1A !important; }

    /* ── Slider values ── */
    .stSlider div { color: #1A1A1A !important; }
    [data-testid="stTickBarMin"], [data-testid="stTickBarMax"] { color: #1A1A1A !important; }
            
    .main-title {
        font-family: 'Playfair Display', serif;
        font-size: 3.2rem;
        color: #1A1A1A;
        letter-spacing: -0.02em;
        margin-bottom: 0;
        line-height: 1.1;
    }
    .main-subtitle {
        font-size: 1.0rem;
        color: #6A5A48;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        margin-top: 4px;
        margin-bottom: 1.6rem;
    }

    .movie-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        border-left: 4px solid #C8503A;
        box-shadow: 0 2px 10px rgba(0,0,0,0.07);
        transition: transform 0.18s;
    }
    .movie-card:hover { transform: translateX(4px); }
    .movie-card-title {
        font-family: 'Playfair Display', serif;
        font-size: 1.1rem;
        color: #111111;
        font-weight: 700;
        margin-bottom: 3px;
    }
    .movie-card-meta { font-size: 0.8rem; color: #6A5A48; }
    .score-badge {
        display: inline-block;
        background: #C8503A;
        color: #fff;
        font-size: 0.73rem;
        padding: 2px 10px;
        border-radius: 20px;
        font-weight: 700;
        float: right;
    }
    .genre-tag {
        display: inline-block;
        background: #EDE8E2;
        color: #5A4030;
        font-size: 0.70rem;
        padding: 2px 8px;
        border-radius: 12px;
        margin-right: 4px;
        margin-top: 4px;
    }

    .metric-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.06);
    }
    .metric-number {
        font-family: 'Playfair Display', serif;
        font-size: 2.4rem;
        color: #C8503A;
        font-weight: 700;
        line-height: 1;
    }
    .metric-label {
        font-size: 0.76rem;
        color: #7A6A58;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-top: 4px;
    }

    .section-header {
        font-family: 'Playfair Display', serif;
        font-size: 1.5rem;
        color: #111111;
        border-bottom: 2px solid #C8503A;
        padding-bottom: 6px;
        margin: 22px 0 14px 0;
    }

    .stTabs [data-baseweb="tab"] {
        font-family: 'Source Sans 3', sans-serif;
        font-size: 0.88rem;
        letter-spacing: 0.05em;
        color: #6A5A48;
    }
    .stTabs [aria-selected="true"] { color: #C8503A !important; }

    .stButton > button {
        background: #C8503A; color: white; border: none;
        border-radius: 8px; font-size: 0.88rem;
        letter-spacing: 0.06em; text-transform: uppercase;
        padding: 10px 28px;
    }
    .stButton > button:hover { background: #A83D2A; color: white; }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }
    div[data-testid="stDecoration"] { display: none; }
</style>
""", unsafe_allow_html=True)


# ─── Data ─────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    movies = pd.DataFrame({
        'title': [
            'The Shawshank Redemption', 'The Godfather', 'The Dark Knight',
            'Pulp Fiction', 'Forrest Gump', 'Inception', 'The Matrix',
            'Goodfellas', 'Fight Club', 'Interstellar',
            'The Silence of the Lambs', "Schindler's List", 'The Lord of the Rings: The Fellowship',
            'Star Wars: A New Hope', 'Jurassic Park', 'The Avengers',
            'Titanic', 'Avatar', 'Gladiator', 'Braveheart',
            'The Lion King', 'Toy Story', 'Finding Nemo', 'Up',
            'WALL-E', 'Spirited Away', 'Princess Mononoke', 'Akira',
            'Parasite', 'Oldboy', 'Crouching Tiger Hidden Dragon',
            'The Grand Budapest Hotel', 'Moonrise Kingdom', 'Amelie',
            'La La Land', 'Whiplash', 'Black Swan', 'Requiem for a Dream',
            'No Country for Old Men', 'There Will Be Blood', 'Fargo',
            'A Beautiful Mind', 'The Imitation Game', 'Good Will Hunting',
            'Dead Poets Society', 'The Truman Show', 'Eternal Sunshine of the Spotless Mind',
            'Memento', 'Donnie Darko', '2001: A Space Odyssey',
            'Blade Runner 2049', 'Ex Machina', 'Her', 'Arrival',
            'Mad Max: Fury Road', 'John Wick', 'Die Hard', 'The Terminator',
            'Aliens', 'Predator', 'RoboCop',
            'The Departed', 'Heat', 'Se7en', 'Zodiac',
            'The Prestige', 'Mulholland Drive', 'Lost Highway', 'Blue Velvet',
            'Chinatown', 'Sunset Boulevard', 'Casablanca', 'Citizen Kane',
            # 2020-2026
            'Tenet', 'Soul', 'Minari', 'Nomadland', 'Promising Young Woman',
            'The Father', 'Judas and the Black Messiah', 'Dune',
            'The Power of the Dog', 'Spencer', 'Licorice Pizza',
            'No Time to Die', 'Shang-Chi and the Legend of the Ten Rings',
            'The Batman', 'Everything Everywhere All at Once', 'Top Gun: Maverick',
            'RRR', 'Avatar: The Way of Water', 'Babylon',
            'Oppenheimer', 'Barbie', 'Killers of the Flower Moon',
            'Saltburn', 'Past Lives', 'The Zone of Interest',
            'Poor Things', 'American Fiction', 'Dune: Part Two',
            'Inside Out 2', 'Alien: Romulus', 'Deadpool and Wolverine',
            'Conclave', 'Emilia Perez', 'Anora',
            'The Brutalist', 'Nosferatu', 'A Complete Unknown',
        ],
        'genre': [
            'Drama', 'Crime,Drama', 'Action,Crime,Drama',
            'Crime,Drama', 'Drama,Romance', 'Action,Sci-Fi,Thriller', 'Action,Sci-Fi',
            'Biography,Crime,Drama', 'Drama,Thriller', 'Adventure,Drama,Sci-Fi',
            'Crime,Drama,Thriller', 'Biography,Drama,History', 'Action,Adventure,Drama',
            'Action,Adventure,Fantasy', 'Action,Adventure,Sci-Fi', 'Action,Adventure,Sci-Fi',
            'Drama,Romance', 'Action,Adventure,Sci-Fi', 'Action,Adventure,Drama', 'Action,Biography,Drama',
            'Animation,Adventure,Drama', 'Animation,Adventure,Comedy', 'Animation,Adventure,Comedy', 'Animation,Adventure,Comedy',
            'Animation,Adventure,Sci-Fi', 'Animation,Adventure,Family', 'Animation,Action,Adventure', 'Animation,Action,Sci-Fi',
            'Comedy,Drama,Thriller', 'Action,Drama,Mystery', 'Action,Drama,Romance',
            'Comedy,Drama,Romance', 'Comedy,Drama,Romance', 'Comedy,Drama,Romance',
            'Comedy,Drama,Music', 'Drama,Music', 'Drama,Thriller', 'Drama',
            'Crime,Drama,Thriller', 'Drama', 'Crime,Drama,Thriller',
            'Biography,Drama', 'Biography,Drama,Thriller', 'Drama,Romance',
            'Comedy,Drama,Romance', 'Comedy,Drama,Sci-Fi', 'Drama,Romance,Sci-Fi',
            'Mystery,Thriller', 'Drama,Sci-Fi,Thriller', 'Adventure,Sci-Fi',
            'Drama,Mystery,Sci-Fi', 'Drama,Sci-Fi,Thriller', 'Drama,Romance,Sci-Fi', 'Drama,Mystery,Sci-Fi',
            'Action,Adventure,Sci-Fi', 'Action,Crime,Thriller', 'Action,Thriller', 'Action,Sci-Fi,Thriller',
            'Action,Horror,Sci-Fi', 'Action,Horror,Sci-Fi', 'Action,Crime,Drama',
            'Crime,Drama,Thriller', 'Action,Crime,Drama', 'Crime,Drama,Mystery', 'Crime,Drama,Mystery',
            'Drama,Mystery,Sci-Fi', 'Drama,Mystery', 'Mystery,Thriller', 'Drama,Mystery,Thriller',
            'Mystery,Noir,Thriller', 'Drama,Noir,Romance', 'Drama,Romance,War', 'Drama,Mystery',
            # 2020-2026
            'Action,Sci-Fi,Thriller', 'Animation,Adventure,Drama', 'Drama', 'Drama', 'Crime,Drama,Thriller',
            'Drama,Thriller', 'Biography,Crime,Drama', 'Action,Adventure,Sci-Fi',
            'Drama,Western', 'Biography,Drama', 'Comedy,Drama,Romance',
            'Action,Adventure,Thriller', 'Action,Adventure,Fantasy',
            'Action,Crime,Drama', 'Action,Adventure,Comedy',
            'Action,Drama', 'Action,Adventure,Drama', 'Action,Adventure,Sci-Fi', 'Comedy,Drama',
            'Biography,Drama,History', 'Comedy,Fantasy', 'Biography,Crime,Drama',
            'Drama,Thriller', 'Drama,Romance', 'Biography,Drama,History',
            'Comedy,Fantasy,Romance', 'Comedy,Drama', 'Action,Adventure,Sci-Fi',
            'Animation,Adventure,Comedy', 'Action,Horror,Sci-Fi', 'Action,Comedy',
            'Drama,Mystery,Thriller', 'Crime,Drama,Music', 'Comedy,Drama,Romance',
            'Biography,Drama', 'Horror', 'Biography,Drama,Music',
        ],
        'year': [
            1994, 1972, 2008, 1994, 1994, 2010, 1999,
            1990, 1999, 2014, 1991, 1993, 2001,
            1977, 1993, 2012, 1997, 2009, 2000, 1995,
            1994, 1995, 2003, 2009, 2008, 2001, 1997, 1988,
            2019, 2003, 2000, 2014, 2012, 2001,
            2016, 2014, 2010, 2000, 2007, 2007, 1996,
            2001, 2014, 1997, 1989, 1998, 2004,
            2000, 2001, 1968, 2017, 2014, 2013, 2016,
            2015, 2014, 1988, 1984, 1986, 1987, 1987,
            2006, 1995, 1995, 2007, 2006, 2001, 1997, 1986,
            1974, 1950, 1942, 1941,
            # 2020-2026
            2020, 2020, 2020, 2020, 2020,
            2020, 2021, 2021,
            2021, 2021, 2021,
            2021, 2021,
            2022, 2022, 2022,
            2022, 2022, 2022,
            2023, 2023, 2023,
            2023, 2023, 2023,
            2023, 2023, 2024,
            2024, 2024, 2024,
            2024, 2024, 2024,
            2024, 2024, 2025,
        ],
        'rating': [
            9.3, 9.2, 9.0, 8.9, 8.8, 8.8, 8.7,
            8.7, 8.8, 8.6, 8.6, 9.0, 8.8,
            8.6, 8.2, 8.0, 7.9, 7.9, 8.5, 8.4,
            8.5, 8.3, 8.1, 8.2, 8.4, 8.6, 8.4, 8.0,
            8.5, 8.4, 7.9, 8.1, 7.8, 8.3,
            8.0, 8.5, 8.0, 8.3, 8.2, 8.2, 8.1,
            8.2, 8.0, 8.3, 8.1, 8.2, 8.3,
            8.5, 8.1, 8.3, 8.0, 7.7, 8.0, 7.9,
            8.1, 7.4, 8.2, 8.1, 8.4, 7.8, 7.5,
            8.5, 8.2, 8.6, 8.1, 8.5, 8.0, 7.9, 8.1,
            8.2, 8.4, 8.5, 8.3,
            # 2020-2026
            7.3, 8.1, 7.5, 7.7, 7.9,
            8.3, 7.5, 8.0,
            6.9, 6.8, 7.4,
            7.3, 7.4,
            7.8, 7.8, 8.3,
            7.8, 7.6, 7.3,
            8.3, 6.9, 7.5,
            7.4, 8.0, 7.9,
            8.0, 7.2, 8.5,
            7.9, 7.2, 7.7,
            7.5, 7.3, 7.7,
            8.1, 7.0, 7.5,
        ],
        'votes': [
            2800000, 1900000, 2700000, 2100000, 2000000, 2400000, 1900000,
            1200000, 2200000, 2000000, 1300000, 1400000, 1800000,
            1400000, 1000000, 1300000, 1100000, 1200000, 1300000, 900000,
            1000000, 1100000, 1100000, 900000, 1000000, 700000, 400000, 200000,
            800000, 400000, 300000, 500000, 300000, 700000,
            600000, 800000, 500000, 400000, 900000, 700000, 600000,
            800000, 700000, 800000, 700000, 600000, 900000,
            1100000, 800000, 700000, 600000, 700000, 800000, 700000,
            500000, 500000, 900000, 800000, 700000, 400000, 300000,
            1300000, 700000, 1600000, 600000, 1200000, 300000, 200000, 500000,
            600000, 300000, 600000, 400000,
            # 2020-2026
            400000, 300000, 120000, 180000, 260000,
            220000, 180000, 750000,
            280000, 150000, 140000,
            400000, 500000,
            850000, 600000, 900000,
            350000, 700000, 200000,
            1100000, 900000, 600000,
            350000, 280000, 250000,
            550000, 200000, 700000,
            500000, 350000, 750000,
            220000, 250000, 280000,
            320000, 200000, 250000,
        ],
        'director': [
            'Frank Darabont', 'Francis Ford Coppola', 'Christopher Nolan',
            'Quentin Tarantino', 'Robert Zemeckis', 'Christopher Nolan', 'Wachowski Sisters',
            'Martin Scorsese', 'David Fincher', 'Christopher Nolan',
            'Jonathan Demme', 'Steven Spielberg', 'Peter Jackson',
            'George Lucas', 'Steven Spielberg', 'Joss Whedon',
            'James Cameron', 'James Cameron', 'Ridley Scott', 'Mel Gibson',
            'Roger Allers', 'John Lasseter', 'Andrew Stanton', 'Pete Docter',
            'Andrew Stanton', 'Hayao Miyazaki', 'Hayao Miyazaki', 'Katsuhiro Otomo',
            'Bong Joon-ho', 'Park Chan-wook', 'Ang Lee',
            'Wes Anderson', 'Wes Anderson', 'Jean-Pierre Jeunet',
            'Damien Chazelle', 'Damien Chazelle', 'Darren Aronofsky', 'Darren Aronofsky',
            'Coen Brothers', 'Paul Thomas Anderson', 'Coen Brothers',
            'Ron Howard', 'Morten Tyldum', 'Gus Van Sant',
            'Peter Weir', 'Peter Weir', 'Michel Gondry',
            'Christopher Nolan', 'Richard Kelly', 'Stanley Kubrick',
            'Denis Villeneuve', 'Alex Garland', 'Spike Jonze', 'Denis Villeneuve',
            'George Miller', 'Chad Stahelski', 'John McTiernan', 'James Cameron',
            'James Cameron', 'John McTiernan', 'Paul Verhoeven',
            'Martin Scorsese', 'Michael Mann', 'David Fincher', 'David Fincher',
            'Christopher Nolan', 'David Lynch', 'David Lynch', 'David Lynch',
            'Roman Polanski', 'Billy Wilder', 'Michael Curtiz', 'Orson Welles',
            # 2020-2026
            'Christopher Nolan', 'Pete Docter', 'Lee Isaac Chung', 'Chloe Zhao', 'Emerald Fennell',
            'Florian Zeller', 'Shaka King', 'Denis Villeneuve',
            'Jane Campion', 'Pablo Larrain', 'Paul Thomas Anderson',
            'Cary Joji Fukunaga', 'Destin Daniel Cretton',
            'Matt Reeves', 'Daniels', 'Joseph Kosinski',
            'S. S. Rajamouli', 'James Cameron', 'Damien Chazelle',
            'Christopher Nolan', 'Greta Gerwig', 'Martin Scorsese',
            'Emerald Fennell', 'Celine Song', 'Jonathan Glazer',
            'Yorgos Lanthimos', 'Cord Jefferson', 'Denis Villeneuve',
            'Pete Docter', 'Fede Alvarez', 'Shawn Levy',
            'Edward Berger', 'Jacques Audiard', 'Sean Baker',
            'Brady Corbet', 'Robert Eggers', 'James Mangold',
        ],
        'runtime': [
            142, 175, 152, 154, 142, 148, 136,
            146, 139, 169, 118, 195, 178,
            121, 127, 143, 194, 162, 155, 177,
            89, 81, 100, 96, 98, 125, 134, 124,
            132, 120, 120, 99, 94, 122,
            128, 107, 108, 102, 122, 158, 98,
            135, 114, 126, 128, 103, 108,
            113, 113, 149, 164, 108, 126, 116,
            120, 101, 132, 107, 137, 107, 102,
            151, 170, 127, 157, 130, 147, 135, 120,
            131, 110, 102, 119,
            # 2020-2026
            150, 101, 115, 107, 113,
            97, 126, 155,
            128, 111, 133,
            163, 132,
            176, 139, 130,
            182, 192, 189,
            180, 114, 206,
            131, 106, 105,
            141, 115, 166,
            100, 119, 127,
            120, 132, 139,
            215, 132, 141,
        ],
        'description': [
            'Two imprisoned men bond over a number of years finding solace and eventual redemption through acts of decency.',
            'The aging patriarch of an organized crime dynasty transfers control to his reluctant son.',
            'Batman raises the stakes in his war on crime when a sadistic criminal known as the Joker emerges.',
            'The lives of two mob hitmen a boxer a gangster and his wife intertwine in four tales of violence and redemption.',
            'The presidencies of Kennedy and Johnson the Vietnam War unfold through the perspective of an Alabama man.',
            'A thief who steals corporate secrets through dream-sharing technology is given the task of planting an idea into a CEO.',
            'A computer hacker learns about the true nature of reality and his role in the war against its controllers.',
            'The story of Henry Hill and his life in the mob covering his relationship with his wife and mob partners.',
            'An insomniac office worker and a devil-may-care soap maker form an underground fight club.',
            'A team of explorers travel through a wormhole in space in an attempt to ensure humanity survival.',
            'A young FBI cadet seeks help from an incarcerated cannibalistic killer to catch another serial killer.',
            'In German-occupied Poland businessman Oskar Schindler gradually becomes concerned for his Jewish workforce.',
            'A young hobbit Frodo along with a Fellowship embarks on a quest to destroy the One Ring.',
            'Luke Skywalker joins forces with a Jedi Knight a cocky pilot and two droids to save the galaxy.',
            'A paleontologist visiting Jurassic Park island is tasked with protecting kids after a power failure.',
            'Earths mightiest heroes must come together and learn to fight as a team to stop the villain Loki.',
            'A seventeen-year-old aristocrat falls in love with a kind but poor artist aboard a ship.',
            'A paraplegic marine dispatched to the moon Pandora becomes torn between following his orders and a new world.',
            'A former Roman General sets out to exact vengeance against the corrupt emperor who murdered his family.',
            'Scottish warrior William Wallace leads his countrymen in a rebellion against English rule.',
            'Lion prince Simba and his father are adored by the animals of the Pride Lands.',
            'A cowboy doll is profoundly threatened by the arrival of a spaceman action figure toy.',
            'After Nemo is captured in the Great Barrier Reef his father embarks on a journey to find him.',
            'A silent Pixar robot discovers an unlikely new purpose on the barren future Earth.',
            'After a lonely robot who has spent years tidying up a deserted Earth meets another robot he begins a journey.',
            'During her parents transformation into pigs a ten-year-old girl works for a witch to free them.',
            'A young woman runs away from home and works at a bathhouse in the spirit world.',
            'A secret military project endangers Neo Tokyo when it turns a biker gang member into a rampaging psychic.',
            'Greed and class discrimination threaten the newly formed relationship between a wealthy family and a poor one.',
            'An amnesiac man seeks revenge against his captors fifteen years after his mysterious captivity.',
            'A young Wudang disciple becomes entangled in a conflict involving a powerful sword stolen from a famous warrior.',
            'The adventures of Gustave H a legendary concierge at a famous European hotel between the wars.',
            'Two young kids Sam and Suzy fall in love escape from home and embark on a journey in coastal New England.',
            'A Parisian girl finds her calling when she decides to change the destinies of people around her.',
            'A jazz musician and aspiring actress fall in love while chasing their dreams in Los Angeles.',
            'A promising young drummer enrolls at a cut-throat music conservatory where the dean will stop at nothing.',
            'A ballet dancer wins the lead in Swan Lake and is perfect for the role of the White Swan.',
            'The drug-induced utopian dreams of four Coney Island residents are shattered when their addictions run deep.',
            'Violence and mayhem ensue after a mysterious killer leaves a bloody trail across the American Southwest.',
            'A ruthless oilman and a preacher vie for control of land and the souls of the people.',
            'Two Minneapolis police officers investigate a series of baffling crimes.',
            'After accepting the Soviets offer to explain his schizophrenia a brilliant but asocial mathematician recovers.',
            'During WWII the English government enlist the help of mathematician Alan Turing to crack the Nazi Enigma machine.',
            'An underprivileged but brilliant young man finds his calling with the help of a psychologist.',
            'English teacher John Keating inspires his students through his unconventional teaching of poetry.',
            'An insurance salesman discovers his whole life is actually a reality TV show.',
            'When Joel discovers Clementine has had him erased from her memory he undergoes the same procedure.',
            'A man with short-term memory loss attempts to track down his wifes murderer.',
            'A troubled teenager is plagued by visions of a large rabbit that manipulates him to commit crimes.',
            'Humanity finds a mysterious black monolith affecting human evolution on both Earth and in space.',
            'A blade runner must pursue and terminate four replicants who stole a ship in space.',
            'A programmer is invited by his CEO to administer the Turing test to an AI housed in a humanoid robot.',
            'A lonely writer develops an unlikely relationship with an operating system designed to meet his every need.',
            'A linguist works with the military to communicate with alien lifeforms after twelve mysterious spacecraft land.',
            'In a post apocalyptic wasteland a woman rebels against a tyrannical ruler in search for her homeland.',
            'An ex-hitman comes out of retirement to track down the gangsters that killed his dog.',
            'An off-duty cop tries to save his estranged wife and several others taken hostage by German terrorists.',
            'A human soldier is sent from 2029 to 1984 to stop an assassin sent to kill Sarah Connor.',
            'Fifty-seven years after leaving Earth a civilian spacecraft is found adrift with its crew slaughtered.',
            'A team of commandos on a mission in a Central American jungle find themselves hunted by an alien hunter.',
            'A future cop named Murphy is killed and resurrected as a cyborg law enforcement officer.',
            'An undercover cop and a mole in the police attempt to identify each other while targeting a mob boss.',
            'A criminal and an undercover police officer struggle to prove their identities in Los Angeles.',
            'Two detectives a rookie and a veteran hunt a serial killer who uses the seven deadly sins as his motives.',
            'A San Francisco based reporter and a detective investigate the Zodiac killer.',
            'Two magicians engage in a competitive rivalry that leads them to make great sacrifices.',
            'An aspiring actress falls in love with a musician after their agents set them on a blind date.',
            'A mysterious man in Hollywood is hired by a blonde woman to investigate her husband.',
            'A car mechanic witnesses a murder committed by the sinister Frank Booth.',
            'A private detective is hired to spy on a socialite but ends up drawn into a complex web of deceit.',
            'A faded actress and her screenwriter descend into a shared fantasy about old Hollywood.',
            'Ilsa and her resistance leader husband encounter her former lover an American bar owner in Casablanca.',
            'The story of the rise of media tycoon Charles Foster Kane is told by the people who knew him.',
            # 2020-2026
            'A CIA operative tries to prevent World War III using a secret time-bending algorithm called Tenet.',
            'A jazz musician discovers his passion for life after he almost dies and is transported to a before-life realm.',
            'A Korean-American family moves to rural Arkansas to start a farm during the 1980s.',
            'A nomadic woman living out of her van travels through the American West after losing everything.',
            'A medical school dropout who was assaulted poses as a nurse to seek revenge on predatory men.',
            'A man with dementia struggles to make sense of his crumbling reality while his family searches for a care solution.',
            'The story of Fred Hampton chairman of the Illinois Black Panther Party and his assassination by the FBI.',
            'A noble family becomes embroiled in a war for the desert planet Arrakis and its most precious resource spice.',
            'A charismatic rancher hires a pair of brothers whose lives are forever changed on his Montana ranch.',
            'Princess Diana challenges the royal family to reclaim her identity during the Christmas holidays of 1991.',
            'Two teenagers navigate early love and ambition in the San Fernando Valley in the early 1970s.',
            'James Bond embarks on his final mission to rescue a kidnapped scientist which leads to a deadly new technology.',
            'Shang-Chi must confront the past he thought he left behind when he is drawn into the Ten Rings organization.',
            'Bruce Wayne unearths corruption in Gotham City while investigating a series of sadistic killings by the Riddler.',
            'A middle-aged Chinese-American woman is swept into a wild multiverse adventure where she alone can save reality.',
            'After more than thirty years of service a legendary naval aviator is called back to train a group of graduates.',
            'A freedom fighter and a police officer join forces to fight a tyrannical British regime in 1920s India.',
            'Jake Sully and Neytiri form a family and do everything to stay together as threats return to planet Pandora.',
            'An ambitious actress and a filmmaker navigate the spectacular boom and catastrophic bust of 1920s Hollywood.',
            'The story of American scientist J. Robert Oppenheimer and his role in the development of the atomic bomb.',
            'Barbie and Ken embark on a journey of self-discovery after Barbie develops an existential crisis.',
            'Members of the Osage Nation are murdered by white settlers after oil is discovered beneath their land.',
            'A wealthy young man inveigles his way into a British aristocratic family becoming increasingly obsessed with them.',
            'Two former childhood sweethearts reunite in New York decades after their youthful romance in South Korea.',
            'The commandant of the Auschwitz concentration camp and his wife try to build a dream life beside the camp.',
            'Bella Baxter is brought back to life by an eccentric scientist and embarks on a wild journey of liberation.',
            'A successful novelist risks his career to produce work that authentically reflects the Black American experience.',
            'Paul Atreides unites with Fremen people and leads the charge against those who destroyed his family.',
            'Riley grapples with the arrival of new and complicated emotions as she enters the turbulent world of adolescence.',
            'A group of astronauts discover a terrifying alien creature aboard an abandoned spacecraft in deep space.',
            'Wade Wilson and Logan unite their powers in a wild adventure across the Marvel multiverse.',
            'A Vatican cardinal investigates a scandal within the walls of the church before a new Pope is elected.',
            'A determined lawyer defends a cartel leader accused of multiple crimes leading to unexpected revelations.',
            'A young dancer falls for an older man and navigates love class and the pursuit of the American Dream.',
            'A Jewish-Hungarian architect flees Europe after World War II to build a new life in America.',
            'A young woman summons the vampire Nosferatu from Transylvania where the creature becomes obsessed with her.',
            'The story of Bob Dylan as a young singer-songwriter who rose to fame in the 1960s New York folk scene.',
        ]
    })
    return movies


@st.cache_data
def build_recommender(df):
    df = df.copy()
    df['combined'] = (
        df['title'] + ' ' +
        df['genre'].str.replace(',', ' ') + ' ' +
        df['director'] + ' ' +
        df['description']
    )
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    tfidf_matrix = tfidf.fit_transform(df['combined'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim


def get_recommendations(title, df, cosine_sim, top_n=10, genre_filter=None, min_rating=0, year_range=None):
    idx = df[df['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:]

    result_indices, result_scores = [], []
    for i, score in sim_scores:
        movie = df.iloc[i]
        if genre_filter and genre_filter != "All":
            if genre_filter not in movie['genre']:
                continue
        if movie['rating'] < min_rating:
            continue
        if year_range:
            if not (year_range[0] <= movie['year'] <= year_range[1]):
                continue
        result_indices.append(i)
        result_scores.append(round(score * 100, 1))
        if len(result_indices) == top_n:
            break

    recs = df.iloc[result_indices].copy()
    recs['similarity'] = result_scores
    return recs


# ─── Load ─────────────────────────────────────────────────────────────────────
df = load_data()
cosine_sim = build_recommender(df)
all_genres = sorted(set(g.strip() for genres in df['genre'] for g in genres.split(',')))

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎬 CineMatch")
    st.markdown("---")
    st.markdown("### Filters")
    selected_movie = st.selectbox("Select a Movie", sorted(df['title'].tolist()))
    genre_filter = st.selectbox("Filter by Genre", ["All"] + all_genres)
    min_rating = st.slider("Minimum IMDb Rating", 0.0, 10.0, 7.5, 0.1)
    year_range = st.slider("Year Range", int(df['year'].min()), int(df['year'].max()), (1970, 2026))
    top_n = st.slider("Recommendations Count", 3, 15, 8)
    st.markdown("---")
    st.markdown("### Dataset Stats")
    st.metric("Total Movies", len(df))
    st.metric("Genres", len(all_genres))
    st.metric("Year Span", f"{df['year'].min()}–{df['year'].max()}")
    st.markdown("---")
    st.markdown("*TF-IDF + Cosine Similarity*")

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">CineMatch</p>', unsafe_allow_html=True)
st.markdown('<p class="main-subtitle">Content-Based Movie Recommendation Engine</p>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
for col, num, lbl in zip(
    [c1, c2, c3, c4],
    [str(len(df)), str(len(all_genres)), f"{df['rating'].mean():.1f}", "TF-IDF"],
    ["Movies Indexed", "Genres", "Avg IMDb Rating", "Algorithm"]
):
    with col:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-number">{num}</div>
            <div class="metric-label">{lbl}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Recommendations", "📊 Data Analytics", "🔍 Movie Explorer", "📈 Model Insights"])

# ════════════════════════════════════════════════════════════════
# TAB 1 — RECOMMENDATIONS
# ════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.markdown('<p class="section-header">Selected Movie</p>', unsafe_allow_html=True)
        sel = df[df['title'] == selected_movie].iloc[0]
        genres_html = "".join([f'<span class="genre-tag">{g.strip()}</span>' for g in sel['genre'].split(',')])
        st.markdown(f"""
        <div class="movie-card" style="border-left:4px solid #3A7CC8;">
            <div class="movie-card-title">{sel['title']}</div>
            <div class="movie-card-meta">📅 {sel['year']} &nbsp;|&nbsp; ⭐ {sel['rating']} &nbsp;|&nbsp; 🎬 {sel['director']}</div>
            <div class="movie-card-meta">⏱️ {sel['runtime']} min</div>
            <br>{genres_html}<br><br>
            <div style="font-size:0.83rem;color:#3A2A1A;line-height:1.5;">{sel['description'][:210]}...</div>
        </div>""", unsafe_allow_html=True)

    with col_right:
        st.markdown('<p class="section-header">Top Recommendations</p>', unsafe_allow_html=True)
        recs = get_recommendations(selected_movie, df, cosine_sim, top_n, genre_filter, min_rating, year_range)
        if recs.empty:
            st.warning("No movies match your filters. Try relaxing the criteria.")
        else:
            for _, row in recs.iterrows():
                g_html = "".join([f'<span class="genre-tag">{g.strip()}</span>' for g in row['genre'].split(',')])
                st.markdown(f"""
                <div class="movie-card">
                    <span class="score-badge">Match {row['similarity']}%</span>
                    <div class="movie-card-title">{row['title']}</div>
                    <div class="movie-card-meta">📅 {row['year']} &nbsp;|&nbsp; ⭐ {row['rating']} &nbsp;|&nbsp; 🎬 {row['director']}</div>
                    {g_html}
                </div>""", unsafe_allow_html=True)

    if not recs.empty:
        st.markdown('<p class="section-header">Similarity Scores</p>', unsafe_allow_html=True)
        fig = px.bar(
            recs.sort_values('similarity'),
            x='similarity', y='title', orientation='h',
            color='similarity',
            color_continuous_scale=[(0, '#E8C4B8'), (0.5, '#C8503A'), (1, '#7A1A0A')],
            labels={'similarity': 'Match Score (%)', 'title': ''},
            text='similarity'
        )
        fig.update_traces(
            texttemplate='%{text}%',
            textposition='outside',
            textfont=dict(color='#1A1A1A', size=12, family='Georgia, serif')
        )
        fig.update_layout(**base_layout(400, extra=dict(
            coloraxis_showscale=False,
            xaxis=dict(
                title='Match Score (%)',
                showgrid=True, gridcolor=GRID_COLOR,
                color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=12),
                range=[0, max(recs['similarity']) + 16]
            ),
            yaxis=dict(
                showgrid=False,
                color='#1A1A1A',
                tickfont=dict(color='#1A1A1A', size=12, family='Georgia, serif')
            ),
        )))
        st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# TAB 2 — DATA ANALYTICS
# ════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<p class="section-header">Dataset Analytics</p>', unsafe_allow_html=True)

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        genre_counts = {}
        for genres in df['genre']:
            for g in genres.split(','):
                g = g.strip()
                genre_counts[g] = genre_counts.get(g, 0) + 1
        genre_df = pd.DataFrame(list(genre_counts.items()), columns=['Genre', 'Count']).sort_values('Count', ascending=True).tail(15)
        fig = px.bar(genre_df, x='Count', y='Genre', orientation='h',
                     color='Count', color_continuous_scale=[(0,'#F0D8CE'),(1,'#C8503A')],
                     title='Genre Distribution')
        fig.update_layout(**base_layout(430, 15, dict(
            coloraxis_showscale=False,
            xaxis=dict(title='Count', showgrid=True, gridcolor=GRID_COLOR, color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=11)),
            yaxis=dict(showgrid=False, color='#1A1A1A', tickfont=dict(color='#1A1A1A', size=11))
        )))
        st.plotly_chart(fig, use_container_width=True)

    with r1c2:
        fig = px.histogram(df, x='rating', nbins=20, color_discrete_sequence=['#C8503A'],
                           title='IMDb Rating Distribution',
                           labels={'rating': 'IMDb Rating', 'count': 'Movies'})
        fig.update_traces(opacity=0.85)
        fig.update_layout(**base_layout(430, 15, dict(
            xaxis=dict(title='IMDb Rating', showgrid=False, color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=12)),
            yaxis=dict(title='Number of Movies', showgrid=True, gridcolor=GRID_COLOR, color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=12))
        )))
        st.plotly_chart(fig, use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        df['decade'] = (df['year'] // 10 * 10).astype(str) + 's'
        decade_df = df.groupby('decade').agg(count=('title','count'), avg_rating=('rating','mean')).reset_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=decade_df['decade'], y=decade_df['count'],
                             name='# Movies', marker_color='#C8503A', opacity=0.82), secondary_y=False)
        fig.add_trace(go.Scatter(x=decade_df['decade'], y=decade_df['avg_rating'],
                                 name='Avg Rating', mode='lines+markers',
                                 line=dict(color='#1A4A8A', width=2.5),
                                 marker=dict(size=7, color='#1A4A8A')), secondary_y=True)
        fig.update_layout(
            title='Movies & Avg Rating by Decade',
            plot_bgcolor='rgba(255,255,255,0.88)', paper_bgcolor='rgba(0,0,0,0)',
            font=PLOT_FONT, height=390,
            margin=dict(l=12,r=20,t=44,b=20),
            title_font=dict(size=15, color='#1A1A1A', family='Georgia, serif'),
            legend=dict(x=0.01, y=0.99, font=dict(color='#1A1A1A', size=12))
        )
        fig.update_yaxes(title_text="Count", secondary_y=False, showgrid=True, gridcolor=GRID_COLOR,
                         tickfont=dict(color='#2A2A2A'), title_font=dict(color='#2A2A2A'))
        fig.update_yaxes(title_text="Avg Rating", secondary_y=True, showgrid=False,
                         tickfont=dict(color='#2A2A2A'), title_font=dict(color='#2A2A2A'))
        fig.update_xaxes(tickfont=dict(color='#2A2A2A', size=11))
        st.plotly_chart(fig, use_container_width=True)

    with r2c2:
        fig = px.scatter(df, x='votes', y='rating', size='runtime',
                         hover_name='title', color='rating',
                         color_continuous_scale=[(0,'#F0D8CE'),(0.5,'#C8503A'),(1,'#4A1A0A')],
                         title='Rating vs Popularity',
                         labels={'votes': 'Number of Votes', 'rating': 'IMDb Rating'})
        fig.update_layout(**base_layout(390, 15, dict(
            coloraxis_showscale=False,
            xaxis=dict(title='Number of Votes', showgrid=True, gridcolor=GRID_COLOR, color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=11)),
            yaxis=dict(title='IMDb Rating', showgrid=True, gridcolor=GRID_COLOR, color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=11))
        )))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<p class="section-header">Top Directors by Avg Rating</p>', unsafe_allow_html=True)
    top_dirs = df.groupby('director').agg(avg_rating=('rating','mean'), count=('title','count')).reset_index()
    top_dirs = top_dirs[top_dirs['count'] >= 2].sort_values('avg_rating', ascending=False).head(12)
    fig = px.bar(top_dirs, x='director', y='avg_rating',
                 color='avg_rating', color_continuous_scale=[(0,'#F0D8CE'),(1,'#8A2A1A')],
                 text='avg_rating', labels={'avg_rating':'Avg IMDb Rating','director':''})
    fig.update_traces(texttemplate='%{text:.2f}', textposition='outside',
                      textfont=dict(color='#1A1A1A', size=12))
    fig.update_layout(**base_layout(370, 15, dict(
        coloraxis_showscale=False,
        margin=dict(l=12,r=20,t=20,b=100),
        xaxis=dict(showgrid=False, tickangle=-32, color='#1A1A1A', tickfont=dict(color='#1A1A1A', size=11)),
        yaxis=dict(showgrid=True, gridcolor=GRID_COLOR, range=[0,10.5], color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=11))
    )))
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig = px.box(df, x='decade', y='runtime', color='decade',
                     title='Runtime by Decade (min)',
                     labels={'runtime':'Runtime (min)','decade':'Decade'},
                     color_discrete_sequence=px.colors.sequential.Reds_r)
        fig.update_layout(**base_layout(360, 15, dict(
            showlegend=False,
            xaxis=dict(showgrid=False, color='#1A1A1A', tickfont=dict(color='#1A1A1A', size=11)),
            yaxis=dict(title='Runtime (min)', showgrid=True, gridcolor=GRID_COLOR, color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=11))
        )))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        top_genres = pd.Series(genre_counts).sort_values(ascending=False).head(10)
        fig = px.pie(values=top_genres.values, names=top_genres.index,
                     title='Top 10 Genres Share',
                     color_discrete_sequence=px.colors.sequential.RdBu)
        fig.update_layout(

            title=dict(
                font=dict(
                    color="black",
                    size=24
                )
            ),

            legend=dict(
                font=dict(
                    color="black",
                    size=16
                )
            )
        )
        fig.update_traces(textfont=dict(color='#1A1A1A', size=12))
        fig.update_layout(**base_layout(360, 15))
        st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# TAB 3 — MOVIE EXPLORER
# ════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<p class="section-header">Browse & Filter Movies</p>', unsafe_allow_html=True)
    e1, e2, e3 = st.columns(3)
    with e1:
        exp_genre = st.selectbox("Genre", ["All"] + all_genres, key="exp_genre")
    with e2:
        exp_min_r = st.slider("Min Rating", 0.0, 10.0, 7.5, 0.1, key="exp_rating")
    with e3:
        exp_year = st.slider("Year Range", int(df['year'].min()), int(df['year'].max()),
                             (1990, 2026), key="exp_year")

    filtered = df.copy()
    if exp_genre != "All":
        filtered = filtered[filtered['genre'].str.contains(exp_genre)]
    filtered = filtered[filtered['rating'] >= exp_min_r]
    filtered = filtered[(filtered['year'] >= exp_year[0]) & (filtered['year'] <= exp_year[1])]

    st.markdown(f"**{len(filtered)} movies found**")
    display_cols = ['title', 'year', 'rating', 'genre', 'director', 'runtime']
    st.dataframe(filtered[display_cols].sort_values('rating', ascending=False).reset_index(drop=True),
                 use_container_width=True, height=420)

    if len(filtered) > 1:
        fig = px.scatter(filtered, x='year', y='rating', hover_name='title',
                         color='rating', size='votes',
                         color_continuous_scale=[(0,'#F0C8B8'),(1,'#8A2A1A')],
                         title='Filtered Movies — Rating over Time',
                         labels={'year':'Year','rating':'IMDb Rating'})
        fig.update_layout(**base_layout(390, 15, dict(
            coloraxis_showscale=False,
            xaxis=dict(title='Year', showgrid=True, gridcolor=GRID_COLOR, color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=12)),
            yaxis=dict(title='IMDb Rating', showgrid=True, gridcolor=GRID_COLOR, color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=12))
        )))
        st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# TAB 4 — MODEL INSIGHTS
# ════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<p class="section-header">How the Recommender Works</p>', unsafe_allow_html=True)
    st.markdown("""
    <div style="background:#FFFFFF;border-radius:14px;padding:24px 28px;box-shadow:0 2px 12px rgba(0,0,0,0.07);margin-bottom:20px;">
        <h4 style="font-family:'Playfair Display',serif;color:#111111;margin-top:0;">Content-Based Filtering Pipeline</h4>
        <div style="display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-top:14px;">
            <div style="background:#EDE8E2;padding:11px 18px;border-radius:8px;text-align:center;font-size:0.80rem;color:#3A2A1A;font-weight:600;">📄 Raw Data<br><span style='font-size:0.68rem;font-weight:400;color:#6A5A48;'>title · genre · director · plot</span></div>
            <div style="color:#C8503A;font-size:1.2rem;">→</div>
            <div style="background:#EDE8E2;padding:11px 18px;border-radius:8px;text-align:center;font-size:0.80rem;color:#3A2A1A;font-weight:600;">🔗 Feature Fusion<br><span style='font-size:0.68rem;font-weight:400;color:#6A5A48;'>combined text field</span></div>
            <div style="color:#C8503A;font-size:1.2rem;">→</div>
            <div style="background:#EDE8E2;padding:11px 18px;border-radius:8px;text-align:center;font-size:0.80rem;color:#3A2A1A;font-weight:600;">🧮 TF-IDF Vectorizer<br><span style='font-size:0.68rem;font-weight:400;color:#6A5A48;'>5000 features · stop words</span></div>
            <div style="color:#C8503A;font-size:1.2rem;">→</div>
            <div style="background:#EDE8E2;padding:11px 18px;border-radius:8px;text-align:center;font-size:0.80rem;color:#3A2A1A;font-weight:600;">📐 Cosine Similarity<br><span style='font-size:0.68rem;font-weight:400;color:#6A5A48;'>N×N pairwise matrix</span></div>
            <div style="color:#C8503A;font-size:1.2rem;">→</div>
            <div style="background:#C8503A;padding:11px 18px;border-radius:8px;text-align:center;font-size:0.80rem;color:#FFF;font-weight:600;">🎯 Ranked Results<br><span style='font-size:0.68rem;font-weight:400;'>top-K movies</span></div>
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<p class="section-header">Similarity Heatmap — Top 15 Rated Movies</p>', unsafe_allow_html=True)
    top15 = df.nlargest(15, 'rating')
    top15_idx = top15.index.tolist()
    heatmap_data = cosine_sim[np.ix_(top15_idx, top15_idx)]
    short_labels = [t[:20] for t in top15['title'].tolist()]
    heatmap_df_vis = pd.DataFrame(heatmap_data, index=short_labels, columns=short_labels)
    fig = px.imshow(heatmap_df_vis,
                    color_continuous_scale=[(0,'#FDFAF7'),(0.5,'#E8A898'),(1,'#8A2A1A')],
                    aspect='auto', title='Cosine Similarity Matrix')
    fig.update_layout(**base_layout(500, 15, dict(
        coloraxis_colorbar=dict(title='Sim', tickfont=dict(color='#1A1A1A', size=11)),
        xaxis=dict(color='#1A1A1A', tickfont=dict(color='#1A1A1A', size=10)),
        yaxis=dict(color='#1A1A1A', tickfont=dict(color='#1A1A1A', size=10))
    )))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<p class="section-header">Similarity Profile for Selected Movie</p>', unsafe_allow_html=True)
    sel_idx = df[df['title'] == selected_movie].index[0]
    all_sims = cosine_sim[sel_idx].copy()
    all_sims[sel_idx] = 0
    sim_series = pd.Series(all_sims, index=df['title'])
    top_sims = sim_series.sort_values(ascending=False).head(20)

    col_x, col_y = st.columns(2)
    with col_x:
        fig = px.histogram(x=all_sims[all_sims > 0], nbins=30,
                           color_discrete_sequence=['#C8503A'],
                           title=f'Similarity Distribution',
                           labels={'x':'Cosine Similarity Score','count':'Movies'})
        fig.update_traces(opacity=0.82)
        fig.update_layout(**base_layout(370, 13, dict(
            xaxis=dict(title='Cosine Similarity Score', showgrid=False, color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=12)),
            yaxis=dict(title='Number of Movies', showgrid=True, gridcolor=GRID_COLOR, color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=12))
        )))
        st.plotly_chart(fig, use_container_width=True)

    with col_y:
        fig = px.bar(x=top_sims.values[::-1], y=top_sims.index[::-1],
                     orientation='h',
                     color=top_sims.values[::-1],
                     color_continuous_scale=[(0,'#F0D8CE'),(1,'#8A2A1A')],
                     title='Top 20 Most Similar Movies',
                     labels={'x':'Cosine Similarity','y':''})
        fig.update_layout(**base_layout(570, 13, dict(
            coloraxis_showscale=False,
            xaxis=dict(title='Cosine Similarity', showgrid=True, gridcolor=GRID_COLOR, color='#2A2A2A', tickfont=dict(color='#2A2A2A', size=11)),
            yaxis=dict(showgrid=False, color='#1A1A1A', tickfont=dict(color='#1A1A1A', size=11))
        )))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<p class="section-header">Evaluation Metrics (Simulated)</p>', unsafe_allow_html=True)
    mc1, mc2, mc3, mc4 = st.columns(4)
    for col, label, value in zip(
        [mc1, mc2, mc3, mc4],
        ['Precision@5', 'Recall@10', 'Coverage', 'Diversity Score'],
        ['0.82', '0.74', '92%', '0.68']
    ):
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-number" style="font-size:2rem;">{value}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)