

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import plotly.express as px
from matplotlib.colors import to_hex
from matplotlib import cm
from io import BytesIO
import PIL.Image
import matplotlib



np.random.seed(212)



# ========== CONFIGURATION GÉNÉRALE ==========
st.set_page_config(
    page_title="Premier League ELO vs HA",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        .main {
            background-color: #f0f2f6;
        }
        .block-container {
            padding-top: 1rem;
        }
        h1 {
            color: #003366;
        }
        .title-style {
            font-size: 40px;
            font-weight: bold;
            color: #1a1a2e;
            text-align: center;
        }
        .subtitle-style {
            font-size: 18px;
            color: #555;
            text-align: center;
            padding-bottom: 10px;
        }
    </style>
""", unsafe_allow_html=True)


# ========== TITRE ==========
st.markdown("""
    <style>
        .title-container {
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .title-style {
            font-size: 40px;
            font-weight: bold;
            color: #004d99;
            text-align: center;
            margin-left: 20px;
        }
        .image-style {
            width: 10%;
            height: auto;
        }
    </style>
""", unsafe_allow_html=True)

# Title and image displayed together
st.markdown('<div class="title-container">'
            '<img class="image-style" src="https://upload.wikimedia.org/wikipedia/en/f/f2/Premier_League_Logo.svg" />'
            '<div class="title-style">Premier League 2022-23 : Match Analyzer by Cluster ⚽</div>'
            '</div>', unsafe_allow_html=True)


# Configuration du menu latéral
# Sidebar Navigation
st.sidebar.title("Navigation")
pages = ["📊 ELOvsHA Analysis", "🎯 Clustering & PCA", "📍 Cluster Visualizations"]
page = st.sidebar.radio("Go to", pages)



# === Fonction ELO ===
def calculate_elo(home_elo, away_elo, home_goals, away_goals, K=30, home_adv=100):
    """Calculate new ELO ratings after a match"""
    goal_diff = home_goals - away_goals
    
    # K adjustment based on goal difference
    if abs(goal_diff) == 2:
        K *= 1.5
    elif abs(goal_diff) == 3:
        K *= 1.75
    elif abs(goal_diff) >= 4:
        K *= (1.75 + (abs(goal_diff)-3)/8)
    
    # Match result
    if home_goals > away_goals:
        W = 1
    elif home_goals == away_goals:
        W = 0.5
    else:
        W = 0
    
    # Expected result calculation
    dr = home_elo - away_elo + home_adv
    We = 1 / (1 + 10**(-dr/400))
    
    delta = round(K * (W - We))
    return home_elo + delta, away_elo - delta, delta

# === Chargement des données ===
@st.cache_data
def load_data():
    file_path = "C:/Users/ZEJLI/Downloads/Football Stats 2021-2024 PL/Premier_League/Premier-league_2022-2023.csv"
    df = pd.read_csv(file_path)

    df['Possession_x'] = (df['Touches_x'] / (df['Touches_x'] + df['Touches_y']) * 100).astype(int)
    df['Possession_y'] = (df['Touches_y'] / (df['Touches_x'] + df['Touches_y']) * 100).astype(int)

    base_features = ['xG', 'Score', 'Fouls', 'Corners', 'Crosses', 'Touches',
                     'Tackles', 'Interceptions', 'Aerials Won', 'Clearances', 
                     'Offsides', 'Goal Kicks', 'Throw Ins', 'Long Balls', 'Possession']

    teams = pd.unique(pd.concat([df['Home'], df['Away']]))
    elos = {team: 1500 for team in teams}

    df['Score'] = df['Score_x'].astype(str) + ' - ' + df['Score_y'].astype(str)

    match_records = []
    for idx, row in df.iterrows():
        home, away = row['Home'], row['Away']
        home_goals, away_goals = map(int, row['Score'].split(' - '))
        new_home, new_away, delta = calculate_elo(elos[home], elos[away], home_goals, away_goals)
        outcome = f"{home} win" if home_goals > away_goals else "Draw" if home_goals == away_goals else f"{away} win"

        match_records.append({
            'Home': home,
            'Away': away,
            'Score': row['Score'],
            'Outcome': outcome,
            'Home Δ ELO': f"+{delta}" if delta > 0 else str(delta),
            'Away Δ ELO': f"-{delta}" if delta > 0 else f"+{-delta}",
            'New Home ELO': new_home,
            'New Away ELO': new_away
        })

        elos[home], elos[away] = new_home, new_away

    results_df = pd.DataFrame(match_records)
    for col in results_df.columns:
        if col not in df.columns:
            df[col] = results_df[col]

    home_df = df.copy()
    home_df['Team'] = home_df['Home']
    home_df['Opponent'] = home_df['Away']
    home_df['Label'] = 1
    for feat in base_features:
        home_df[feat] = home_df[f"{feat}_x"]
    home_df['New ELO'] = home_df['New Home ELO']
    home_df['Δ ELO'] = home_df['Home Δ ELO']

    away_df = df.copy()
    away_df['Team'] = away_df['Away']
    away_df['Opponent'] = away_df['Home']
    away_df['Label'] = 0
    for feat in base_features:
        away_df[feat] = away_df[f"{feat}_y"]
    away_df['New ELO'] = away_df['New Away ELO']
    away_df['Δ ELO'] = away_df['Away Δ ELO']

    pl_team_stats = pd.concat([home_df, away_df], ignore_index=True)
    pl_team_stats['Outcome'] = pl_team_stats['Outcome']

    columns_to_show = ['Team', 'Opponent', 'Label', 'xG', 'Score', 'Fouls', 'Corners', 'Crosses', 'Touches',
                       'Tackles', 'Clearances', 'Offsides', 'Goal Kicks', 'Throw Ins', 'Long Balls', 'Possession',
                       'New ELO', 'Δ ELO', 'Outcome']

    pl_team_stats = pl_team_stats[columns_to_show]
    pl_team_stats.fillna(pl_team_stats.mean(numeric_only=True), inplace=True)

    return pl_team_stats

# === App Streamlit ===

if page == pages[0]:

    st.markdown("---")

    
   ## ===== Intro =======
    st.markdown("""
        <style>
            .subtitle-style {
                font-size: 24px;
                font-weight: bold;
                color: #007bff;
                text-align: center;
                padding: 10px;
                background: linear-gradient(45deg, #007bff, #00c6ff);
                -webkit-background-clip: text;
                color: transparent;
                box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
                border-radius: 5px;
                margin-top: 0px;  /* Set to 0 to remove extra space */
            }
        </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="subtitle-style">Cluster performance visualization by match, based on ELO and Home/Away performance</div>', unsafe_allow_html=True)




    # Chargement des données
    pl_team_stats = load_data()

    # Préparation des données pour le clustering
    features = ['xG', 'Fouls', 'Corners', 'Crosses', 'Touches', 'Tackles', 'Clearances',
                'Offsides', 'Goal Kicks', 'Throw Ins', 'Long Balls', 'Possession', 'New ELO']
    X = MinMaxScaler().fit_transform(pl_team_stats[features])
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    pl_team_stats['Cluster'] = kmeans.fit_predict(X)

    # Fonction de coloration conditionnelle basée sur le signe (pour des chaînes de caractères)
    def color_from_delta(val, reference_column):
        def style_func(row):
            delta = row[reference_column]
            color = 'green' if str(delta).startswith('+') else 'red' if str(delta).startswith('-') else 'black'
            return [f'color: {color}' if col in ['Δ ELO', 'New ELO', 'Team'] else '' for col in row.index]
        return style_func


    # ========== VISUALISATION ==========

    st.markdown("""
        <br><br>
        <h2 style="font-size: 32px; font-weight: bold; color: #007bff; text-align: left;">🔍 Explore by Cluster or by Team</h2>
    """, unsafe_allow_html=True)

    mode = st.radio("Select view mode:", ["🌐 Global (All Teams)", "🏟️ By Team"])

    if mode == "🌐 Global (All Teams)":
        cluster_options = sorted(pl_team_stats['Cluster'].dropna().unique())
        selected_cluster = st.selectbox("Select a cluster:", options=["All"] + list(cluster_options))

        filtered_data = pl_team_stats.copy()
        if selected_cluster != "All":
            filtered_data = filtered_data[filtered_data['Cluster'] == selected_cluster]

        st.subheader(f"📊 Results for Cluster {selected_cluster}" if selected_cluster != "All" else "📊 Results for All Teams")

        # Apply conditional coloring
        styled_df = filtered_data.style.apply(color_from_delta(val=None, reference_column='Δ ELO'), axis=1)

        st.dataframe(styled_df, use_container_width=True)
        st.markdown(f"**🧮 Dataset Dimensions:** `{filtered_data.shape[0]}` rows × `{filtered_data.shape[1]}` columns")

    else:
        team_name = st.selectbox("🔎 Choose a team to analyze:", sorted(pl_team_stats['Team'].unique()))
        team_data = pl_team_stats[(pl_team_stats['Team'] == team_name) | (pl_team_stats['Opponent'] == team_name)]
        selected_cluster = st.selectbox("Filter by cluster:", options=["All"] + sorted(team_data['Cluster'].unique()))

        if selected_cluster != "All":
            team_data = team_data[team_data['Cluster'] == selected_cluster]

        st.subheader(f"📌 {team_name} – Cluster {selected_cluster}" if selected_cluster != "All" else f"📌 All matches of {team_name}")

        # Apply conditional coloring
        styled_df = team_data.style.apply(color_from_delta(val=None, reference_column='Δ ELO'), axis=1)

        st.dataframe(styled_df, use_container_width=True)
        st.markdown(f"**🧮 Dataset Dimensions:** `{team_data.shape[0]}` rows × `{team_data.shape[1]}` columns")




# ========== PAGE: CLUSTERING & PCA ==========
elif page == pages[1]:

    pl_team_stats = load_data()

    features = ['xG', 'Fouls', 'Corners', 'Crosses', 'Touches', 'Tackles', 'Clearances',
                'Offsides', 'Goal Kicks', 'Throw Ins', 'Long Balls', 'Possession', 'New ELO']
    X = MinMaxScaler().fit_transform(pl_team_stats[features])
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    pl_team_stats['Cluster'] = kmeans.fit_predict(X)
    
    
    def render_matplotlib_fig(fig, width=400):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        img = PIL.Image.open(buf)
        st.image(img, width=width)
    

    # ====== TITLE ======
    st.markdown("""
        <br><hr>
        <h2 style="font-size: 32px; font-weight: bold; color: #007bff;">📊 Cluster Visualization (2D & 3D)</h2>
    """, unsafe_allow_html=True)

    # ====== COLOR SETUP (viridis - consistent across matplotlib & plotly) ======
    cmap = matplotlib.colormaps.get_cmap('viridis').resampled(4)
    cluster_colors = [to_hex(cmap(i)) for i in range(4)]

    # ====== Selector ======
    viz_option = st.radio(
        "Select Visualization:",
        ["2D PCA", "3D PCA", "3D Interactive", "Show All"],
        horizontal=True
    )

    # ====== PCA ======
    X_pca_2d = PCA(n_components=2).fit_transform(X)
    X_pca_3d = PCA(n_components=3).fit_transform(X)

    # ====== Plotly Interactive 3D ======
    pca_df = pd.DataFrame(X_pca_3d, columns=['PCA1', 'PCA2', 'PCA3'])
    pca_df['Cluster'] = pl_team_stats['Cluster'].astype(str)
    pca_df['Team'] = pl_team_stats['Team']
    pca_df['Opponent'] = pl_team_stats['Opponent']
    pca_df['Label'] = pl_team_stats['Label'].replace({1: 'Home', 0: 'Away'})
    pca_df['New ELO'] = pl_team_stats['New ELO']
    pca_df['Δ ELO'] = pl_team_stats['Δ ELO']
    pca_df['Outcome'] = pl_team_stats['Outcome']

    fig_plotly = go.Figure()
    for i, cluster in enumerate(pca_df['Cluster'].unique()):
        cluster_data = pca_df[pca_df['Cluster'] == cluster]
        fig_plotly.add_trace(go.Scatter3d(
            x=cluster_data['PCA1'],
            y=cluster_data['PCA2'],
            z=cluster_data['PCA3'],
            mode='markers',
            name=f"Cluster {cluster}",
            marker=dict(size=6, color=cluster_colors[int(cluster)], opacity=0.85),
            customdata=cluster_data[['Team', 'Opponent', 'Label', 'New ELO', 'Outcome', 'Δ ELO']],
            hovertemplate=(
                "<b>Team:</b> %{customdata[0]}<br>" +
                "<b>Opponent:</b> %{customdata[1]}<br>" +
                "<b>Label:</b> %{customdata[2]}<br>" +
                "<b>New ELO:</b> %{customdata[3]}<br>" +
                "<b>Outcome:</b> %{customdata[4]}<br>" +
                "<b>Δ ELO:</b> %{customdata[5]}"
            )
        ))

    fig_plotly.update_layout(
        title='K-Means Clustering - PCA 3D (Interactive)',
        template='plotly_dark',
        scene=dict(
            xaxis_title='PCA1',
            yaxis_title='PCA2',
            zaxis_title='PCA3',
            bgcolor='rgb(20,20,20)'
        ),
        margin=dict(l=10, r=10, b=10, t=50),
        scene_camera=dict(eye=dict(x=1.3, y=1.3, z=1)),
        legend=dict(x=0, y=1, font=dict(color='white')),
        width=1200,  # Augmenter la largeur ici
        height=800  # Vous pouvez aussi ajuster la hauteur si nécessaire
    )

    # ====== FUNCTIONS: Plots 2D & 3D (matplotlib) ======
    def plot_2d():
        # Augmenter la largeur tout en maintenant une hauteur fixe
        fig, ax = plt.subplots(figsize=(8, 8))  

        # Fond noir pour les axes mais fond blanc pour la fenêtre
        fig.patch.set_facecolor('black')  # Fond blanc pour la figure
        ax.set_facecolor('black')  # Fond noir pour l'axe

        # Tracer les points avec seaborn
        sns.scatterplot(
            x=X_pca_2d[:, 0], y=X_pca_2d[:, 1],
            hue=pl_team_stats['Cluster'],
            palette=cluster_colors, s=80, edgecolor='k', ax=ax
        )

        # Titre en blanc
        ax.set_title('PCA 2D', color='white')  
        ax.set_xlabel('PCA1', color='white')  # Axe X en blanc
        ax.set_ylabel('PCA2', color='white')  # Axe Y en blanc

        # Légende ajustée, texte en blanc et fond noir, avec cercles comme symboles
        handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=cluster_colors[i], markersize=10) 
                   for i in range(4)]  # Nombre de clusters
        legend = ax.legend(handles, [f'{i}' for i in range(4)], title="Cluster", title_fontsize='large', 
                           facecolor='black', framealpha=1, labelcolor='white', loc='upper right')

            # Ajouter une bordure blanche autour de la fenêtre du graphique
        ax.spines['top'].set_color('white')  # Bordure en haut
        ax.spines['right'].set_color('white')  # Bordure à droite
        ax.spines['left'].set_color('white')  # Bordure à gauche
        ax.spines['bottom'].set_color('white')  # Bordure en bas

        ax.spines['top'].set_linewidth(2)  # Epaisseur de la bordure en haut
        ax.spines['right'].set_linewidth(2)  # Epaisseur de la bordure à droite
        ax.spines['left'].set_linewidth(2)  # Epaisseur de la bordure à gauche
        ax.spines['bottom'].set_linewidth(2)  # Epaisseur de la bordure en bas


        # Modification des couleurs du titre et des étiquettes dans la légende
        legend.get_title().set_color('white')  # Titre de la légende en blanc
        for label in legend.get_texts():
            label.set_color('white')  # Texte des étiquettes en blanc

        # Modifier la couleur des chiffres sur les axes pour qu'ils soient blancs
        ax.tick_params(axis='both', colors='white')  # Change la couleur des ticks (échelles) en blanc

        # Supprimer la grille
        ax.grid(False)  # Enlève la grille

        # Ajuste l'espacement pour éviter que la légende ne coupe le graphique
        plt.tight_layout()

        return fig




    def plot_3d():
        fig = plt.figure(figsize=(10, 10))  
        ax = fig.add_subplot(111, projection='3d', facecolor='black')  # Fond noir pour le graphique


        # Tracer les points 3D avec les couleurs des clusters
        scatter = ax.scatter(
            X_pca_3d[:, 0], X_pca_3d[:, 1], X_pca_3d[:, 2],
            c=[cluster_colors[i] for i in pl_team_stats['Cluster']],
            s=50, edgecolor='k'
        )

        # Titre en blanc et fond noir
        ax.set_title('PCA 3D', color='black')  
        ax.set_xlabel('PCA1', color='white')  # Axe X en blanc
        ax.set_ylabel('PCA2', color='white')  # Axe Y en blanc
        ax.set_zlabel('PCA3', color='white')  # Axe Z en blanc


        # Légende ajustée, texte en blanc et fond noir
        handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=cluster_colors[i], markersize=10) 
                   for i in range(4)]  # Nombre de clusters
        legend = ax.legend(handles, [f'{i}' for i in range(4)], title="Cluster", title_fontsize='large', 
                                facecolor='black', framealpha=1, labelcolor='white', loc='upper right')

        # Modification des couleurs du titre et des étiquettes dans la légende
        legend.get_title().set_color('white')  # Titre de la légende en blanc
        for label in legend.get_texts():
            label.set_color('white')  # Texte des étiquettes en blanc

        # Ajuste l'espacement pour éviter que la légende ne coupe le graphique
        plt.tight_layout()

        return fig





    # ====== DISPLAY OPTIONS ======
    if viz_option == "2D PCA":
        fig = plot_2d()
        with st.container():
            st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
            render_matplotlib_fig(fig, width=930)
            st.markdown("</div>", unsafe_allow_html=True)

    elif viz_option == "3D PCA":
        fig = plot_3d()
        with st.container():
            st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
            render_matplotlib_fig(fig, width=900)  
            st.markdown("</div>", unsafe_allow_html=True)

    elif viz_option == "3D Interactive":
        st.plotly_chart(fig_plotly, use_container_width=True)

    elif viz_option == "Show All":
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
            render_matplotlib_fig(plot_2d(), width=930)
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
            render_matplotlib_fig(plot_3d(), width=900) # pour que ce soit alignés avec celui 2d
            st.markdown("</div>", unsafe_allow_html=True)

        st.plotly_chart(fig_plotly, use_container_width=True)




# ==========  PAGE 3 : CLUSTER VISUALIZATIONS ==========
elif page == pages[2]:

    pl_team_stats = load_data()

    features = ['xG', 'Fouls', 'Corners', 'Crosses', 'Touches', 'Tackles', 'Clearances',
                'Offsides', 'Goal Kicks', 'Throw Ins', 'Long Balls', 'Possession', 'New ELO']
    X = MinMaxScaler().fit_transform(pl_team_stats[features])
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    pl_team_stats['Cluster'] = kmeans.fit_predict(X)
    
    
    def render_matplotlib_fig(fig, width=400):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        img = PIL.Image.open(buf)
        st.image(img, width=width)
    

    # ====== TITLE ======
    st.markdown("""
        <br><hr>
        <h2 style="font-size: 32px; font-weight: bold; color: #007bff;">📊 K-Means Results Visualization  </h2>
    """, unsafe_allow_html=True)


    # ====== Selector ======
    viz_option2 = st.radio(
        "Select Visualization:",
        ["📌 Cluster Overview – Teams Positioning", "📊 Match Count per Cluster", "🌀 Interactive Cluster Map", "🌐 Show All Visualizations"],
        horizontal=True
    )



    # ========== Cluster Overview ===========
    def plot_graph_1():
        teams_by_cluster = (
            pl_team_stats[['Team', 'Cluster']]
            .drop_duplicates()
            .groupby('Cluster')['Team']
            .apply(list)
            .reset_index(name='Teams')
        )
        cluster_colors = sns.color_palette("dark", n_colors=len(teams_by_cluster))
        fig, ax = plt.subplots(figsize=(10, 8))
        for idx, row in teams_by_cluster.iterrows():
            teams = row['Teams']
            y_pos = list(range(len(teams)))
            x_vals = [idx] * len(teams)
            ax.scatter(x_vals, y_pos, label=f'Cluster {row["Cluster"]}', color=cluster_colors[idx], s=100, alpha=0.7)
            for i, team in enumerate(teams):
                ax.text(x_vals[i] + 0.05, y_pos[i], team, va='center', fontsize=9, color=cluster_colors[idx])
        ax.set_yticks([])
        ax.set_xticks(range(len(teams_by_cluster)))
        ax.set_xticklabels([f'Cluster {i}' for i in range(len(teams_by_cluster))], fontsize=12)
        ax.set_title('Teams by Cluster (KMeans Clustering Results)', fontsize=14, fontweight='bold')
        sns.despine(left=True, bottom=True)
        fig.tight_layout()
        return fig  # ✅ RETOUR DE LA FIGURE


    # ============ Match Count ==============
    def plot_graph_2():

        # Compter le nombre de matchs par équipe dans chaque cluster
        top_teams_per_cluster = (
            pl_team_stats.groupby(['Cluster', 'Team'])
            .size()
            .reset_index(name='Match Count')
            .sort_values(['Cluster', 'Match Count'], ascending=[True, False])
        )

        # Créer les graphiques pour chaque cluster
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        clusters = sorted(top_teams_per_cluster['Cluster'].unique())
        for idx, cluster in enumerate(clusters):
            cluster_data = top_teams_per_cluster[top_teams_per_cluster['Cluster'] == cluster]
            ax = axes[idx // 2, idx % 2]
            ax.set_facecolor('whitesmoke')
            sns.barplot(x='Match Count', y='Team', data=cluster_data, ax=ax, palette="coolwarm", errorbar=None)
            for p in ax.patches:
                ax.annotate(f'{int(p.get_width())}', (p.get_x() + p.get_width() - 0.5, p.get_y() + p.get_height() / 2),
                            ha='center', va='center', fontsize=10, color='black', fontweight='bold')
            ax.set_title(f'Cluster {cluster}', fontsize=14, fontweight='bold')
            ax.set_xlabel('Number of Matches', fontsize=12)
            ax.set_ylabel('Teams', fontsize=12)
            max_value = cluster_data['Match Count'].max()
            ax.set_xlim(0, max_value + 1)
            ax.set_xticks(range(0, int(max_value) + 5, 5))

        plt.suptitle('Teams by Cluster Sorted by Match Count', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        return fig  # ✅ RETOUR DE LA FIGURE




    # ===== Interractive Cluster  ========
    def plot_graph_3():
        # Données
        teams = ['Crystal Palace', 'Fulham', 'Tottenham', 'Newcastle Utd', 'Leeds United', 'Bournemouth',
                 'Everton', 'Leicester City', 'Manchester Utd', 'West Ham', 'Aston Villa', 'Manchester City',
                 'Southampton', 'Wolves', 'Arsenal', 'Brighton', 'Brentford', "Nott'ham Forest", 'Chelsea', 'Liverpool']


        # Comptabiliser les matchs à domicile et à l'extérieur pour chaque équipe dans chaque cluster
        team_counts = pl_team_stats.groupby(['Cluster', 'Team']).size().unstack(fill_value=0)
        opponent_counts = pl_team_stats.groupby(['Cluster', 'Opponent']).size().unstack(fill_value=0)

        # Création d'un DataFrame combiné pour obtenir "Team vs Opponent" pour chaque équipe et chaque cluster
        result = pd.DataFrame(index=pl_team_stats['Team'].unique())  # Index par équipe
        for cluster in pl_team_stats['Cluster'].unique():
            team_opponent = []
            for team in result.index:
                # Comptabiliser les matchs entre 'Team' et 'Opponent' dans chaque cluster
                team_matches = team_counts.loc[cluster, team] if team in team_counts.columns else 0
                opponent_matches = opponent_counts.loc[cluster, team] if team in opponent_counts.columns else 0
                team_opponent.append(f"{team_matches} vs {opponent_matches}")

            result[f"Cluster_{cluster}"] = team_opponent

        # Trier le DataFrame `result` par ordre de clusters
        result = result[sorted(result.columns, key=lambda x: int(x.split('_')[1]))]


        # On extrait les premiers nombres avant "vs"
        first_values = result.map(lambda x: int(x.split(' vs ')[0]))

        # On crée une liste de listes : une par cluster (colonne)
        cluster_values = [first_values[col].tolist() for col in first_values.columns]


        # On extrait les premiers nombres avant "vs"
        first_values2 = result.map(lambda x: int(x.split(' vs ')[0]))

        # On crée une liste de listes : une par cluster (colonne)
        cluster_values2 = [first_values[col].tolist() for col in first_values.columns]




        home_by_cluster = cluster_values

        away_by_cluster = cluster_values2

        data = []
        for cluster_id in range(4):
            for i, team in enumerate(teams):
                # Vérification pour s'assurer que les indices sont corrects
                if cluster_id < len(home_by_cluster) and i < len(home_by_cluster[cluster_id]):
                    home = home_by_cluster[cluster_id][i]
                    away = away_by_cluster[cluster_id][i]
                    total = home + away
                    data.append([team, cluster_id, home, away, total])

        df = pd.DataFrame(data, columns=['Team', 'Cluster', 'Home', 'Away', 'Total'])

        cluster_centers = [(-2.5, 2.5), (2.5, 2.5), (-2.5, -2.5), (2.5, -2.5)]
        positions = []
        r_max = 1.4
        r_min = 0.4
        np.random.seed(42)
        for cluster in range(4):
            cx, cy = cluster_centers[cluster]
            cluster_data = df[df['Cluster'] == cluster]
            for _ in range(len(cluster_data)):
                r = np.random.uniform(r_min, r_max)
                theta = np.random.uniform(0, 2 * np.pi)
                x = cx + r * np.cos(theta)
                y = cy + r * np.sin(theta)
                positions.append((x, y))
        df['x'], df['y'] = zip(*positions)

        points = go.Scatter(
            x=df['x'], y=df['y'],
            mode='markers',
            marker=dict(symbol='x', size=13, color='rgba(33, 113, 181, 0.9)', line=dict(width=2)),
            text=df['Team'],
            customdata=np.stack((df['Home'], df['Away']), axis=-1),
            hovertemplate="<b>%{text}</b><br>🏠 Home: %{customdata[0]}<br>🚌 Away: %{customdata[1]}<extra></extra>",
            showlegend=False
        )

        def make_circle(cx, cy, r=1.7):
            theta = np.linspace(0, 2 * np.pi, 200)
            x = cx + r * np.cos(theta)
            y = cy + r * np.sin(theta)
            return go.Scatter(x=x, y=y, mode='lines',
                              line=dict(color='lightgray', width=2, dash='dot'),
                              fill='toself', fillcolor='rgba(173, 216, 230, 0.06)',
                              hoverinfo='skip', showlegend=False)

        circles = [make_circle(cx, cy) for cx, cy in cluster_centers]
        annotations = [dict(x=cx, y=cy + 2, text=f"Cluster {i}", showarrow=False,
                            font=dict(size=14, color="gray")) for i, (cx, cy) in enumerate(cluster_centers)]

        fig = go.Figure(data=circles + [points])
        fig.update_layout(
            title=dict(
                text="<b>Team Match Distribution by Cluster</b><br><span style='font-size:14px;'>Premier League 2022 – Home vs Away breakdown</span>",
                font=dict(size=20, family="Open Sans", color="#2c3e50"),
                x=0.5, xanchor='center'
            ),
            xaxis=dict(showgrid=False, zeroline=False, visible=False),
            yaxis=dict(showgrid=False, zeroline=False, visible=False, scaleanchor="x", scaleratio=1),
            plot_bgcolor='white',
            height=800,
            width=1000,
            margin=dict(t=90, l=20, r=20, b=40),
            annotations=annotations,
            font=dict(family="Open Sans", size=12, color="#34495e")
        )
        st.plotly_chart(fig, use_container_width=True)




    # ====== DISPLAY OPTIONS ======
    if viz_option2 == "📌 Cluster Overview – Teams Positioning":
        fig = plot_graph_1()
        with st.container():
            st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
            render_matplotlib_fig(fig, width=830)
            st.markdown("</div>", unsafe_allow_html=True)

    elif viz_option2 == "📊 Match Count per Cluster":
        fig = plot_graph_2()
        with st.container():
            st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
            render_matplotlib_fig(fig, width = 850)  
            st.markdown("</div>", unsafe_allow_html=True)

    elif viz_option2 == "🌀 Interactive Cluster Map":
        plot_graph_3()

    elif viz_option2 == "🌐 Show All Visualizations":
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
            render_matplotlib_fig(plot_graph_1(), width=800)
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
            render_matplotlib_fig(plot_graph_2(), width=950) 
            st.markdown("</div>", unsafe_allow_html=True)

        plot_graph_3()
