from __future__ import annotations

import hashlib
import json
import random
from typing import Any

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from streamlit_folium import st_folium


# =============================================================================
# CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="TSP Casablanca | Optimisation par algorithme génétique",
    page_icon="🚚",
    layout="wide",
)

CASA_CENTER = (33.5731, -7.5898)
CASA_BOUNDS = {
    "lat_min": 33.42,
    "lat_max": 33.72,
    "lng_min": -7.82,
    "lng_max": -7.40,
}
OSRM_BASE_URL = "https://router.project-osrm.org"
REQUEST_HEADERS = {"User-Agent": "TSP-Casablanca-Streamlit/1.0"}

st.title("🚚 Optimisation du TSP — Casablanca")
st.caption(
    "Planification d'une tournée cyclique avec distances routières OpenStreetMap "
    "et algorithme génétique."
)


# =============================================================================
# DONNÉES DE DÉMONSTRATION
# =============================================================================
def generate_casablanca_sample(seed: int = 42) -> pd.DataFrame:
    """Coordonnées de démonstration situées dans différents quartiers de Casablanca."""
    neighborhoods = [
        ("Maarif", 33.5831, -7.6324),
        ("Anfa", 33.5912, -7.6645),
        ("Aïn Sebaâ", 33.6085, -7.5332),
        ("Hay Hassani", 33.5562, -7.6781),
        ("Sidi Maarouf", 33.5358, -7.6489),
        ("Bourgogne", 33.5968, -7.6412),
        ("Mers Sultan", 33.5789, -7.6115),
        ("Sidi Bernoussi", 33.6152, -7.5018),
        ("California", 33.5491, -7.6194),
        ("Habous", 33.5724, -7.6031),
        ("Belvédère", 33.5915, -7.5892),
        ("Roches Noires", 33.5982, -7.5754),
        ("Oasis", 33.5588, -7.6311),
        ("Gauthier", 33.5889, -7.6248),
        ("Aïn Diab", 33.5945, -7.6882),
        ("Sbata", 33.5534, -7.5642),
        ("Moulay Rachid", 33.5621, -7.5418),
        ("Hay Mohammadi", 33.5864, -7.5625),
        ("Oulfa", 33.5512, -7.6654),
        ("Beauséjour", 33.5728, -7.6481),
        ("Val Fleuri", 33.5762, -7.6389),
        ("Bouskoura Nord", 33.5125, -7.6345),
        ("Dar Bouazza Est", 33.5290, -7.7110),
        ("Tit Mellil Ouest", 33.5680, -7.4920),
        ("Lissasfa", 33.5312, -7.6689),
    ]
    rng = np.random.default_rng(seed)
    rows = []
    for i, (name, lat, lng) in enumerate(neighborhoods):
        # Petite variation pour éviter des points strictement superposés.
        p_lat = float(np.clip(lat + rng.normal(0, 0.0012), CASA_BOUNDS["lat_min"], CASA_BOUNDS["lat_max"]))
        p_lng = float(np.clip(lng + rng.normal(0, 0.0012), CASA_BOUNDS["lng_min"], CASA_BOUNDS["lng_max"]))
        rows.append({"client": f"Client {i + 1} — {name}", "lat": round(p_lat, 6), "lng": round(p_lng, 6)})
    return pd.DataFrame(rows)


# =============================================================================
# VALIDATION DES COORDONNÉES
# =============================================================================
def validate_clients(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"lat", "lng"}
    if not required.issubset(frame.columns):
        raise ValueError("Le fichier CSV doit contenir les colonnes lat et lng.")
    clean = frame.copy()
    clean["lat"] = pd.to_numeric(clean["lat"], errors="coerce")
    clean["lng"] = pd.to_numeric(clean["lng"], errors="coerce")
    clean = clean.dropna(subset=["lat", "lng"]).reset_index(drop=True)
    if "client" not in clean.columns:
        clean["client"] = [f"Client {i + 1}" for i in range(len(clean))]
    clean["client"] = clean["client"].astype(str)
    if not clean["lat"].between(-90, 90).all() or not clean["lng"].between(-180, 180).all():
        raise ValueError("Certaines coordonnées GPS sont hors des plages latitude/longitude valides.")
    outside = clean[
        ~clean["lat"].between(CASA_BOUNDS["lat_min"], CASA_BOUNDS["lat_max"])
        | ~clean["lng"].between(CASA_BOUNDS["lng_min"], CASA_BOUNDS["lng_max"])
    ]
    if not outside.empty:
        raise ValueError(
            "Certaines coordonnées sont en dehors de la zone de Casablanca définie par l'application. "
            "Vérifiez les lignes du CSV."
        )
    if clean.duplicated(subset=["lat", "lng"]).any():
        raise ValueError("Deux clients ont exactement les mêmes coordonnées. Modifiez l'un des points.")
    return clean[["client", "lat", "lng"]]


# =============================================================================
# DISTANCES ET ITINÉRAIRES ROUTIERS OSRM — AUCUN FALLBACK À VOL D'OISEAU
# =============================================================================
@st.cache_data(ttl=1800, show_spinner=False)
def get_road_matrices(
    coords: tuple[tuple[float, float], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Matrices routières OSRM :
    - distance en kilomètres ;
    - durée de conduite en minutes.

    En cas d'indisponibilité ou de valeur manquante, lève une erreur.
    Aucune distance Haversine / à vol d'oiseau n'est substituée.
    """
    if len(coords) < 6:
        raise ValueError("Il faut un dépôt et au moins cinq clients.")
    coords_str = ";".join(f"{lng:.6f},{lat:.6f}" for lat, lng in coords)
    url = f"{OSRM_BASE_URL}/table/v1/driving/{coords_str}"
    try:
        response = requests.get(
            url,
            params={"annotations": "distance,duration"},
            headers=REQUEST_HEADERS,
            timeout=(8, 45),
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Le serveur de routage OSRM est inaccessible. Vérifiez votre connexion puis réessayez. "
            "Aucun calcul à vol d'oiseau n'a été utilisé."
        ) from exc
    except ValueError as exc:
        raise RuntimeError("La réponse du serveur OSRM n'est pas un JSON valide.") from exc

    if payload.get("code") != "Ok":
        raise RuntimeError(f"OSRM a refusé le calcul : {payload.get('code', 'erreur inconnue')}.")
    if "distances" not in payload or "durations" not in payload:
        raise RuntimeError("OSRM n'a pas retourné les matrices de distances et de durées.")

    # La conversion float transforme les valeurs JSON null en NaN.
    distance_m = np.array(payload["distances"], dtype=float)
    duration_s = np.array(payload["durations"], dtype=float)
    expected_shape = (len(coords), len(coords))
    if distance_m.shape != expected_shape or duration_s.shape != expected_shape:
        raise RuntimeError("La taille des matrices retournées par OSRM est incorrecte.")
    if not np.isfinite(distance_m).all() or not np.isfinite(duration_s).all():
        raise RuntimeError(
            "OSRM n'a pas trouvé de liaison routière pour au moins une paire de points. "
            "Déplacez les clients concernés sur une route accessible."
        )
    if (distance_m < 0).any() or (duration_s < 0).any():
        raise RuntimeError("OSRM a retourné une distance ou une durée invalide.")

    return distance_m / 1000.0, duration_s / 60.0


@st.cache_data(ttl=1800, show_spinner=False)
def get_street_route_geometry(
    ordered_coords: tuple[tuple[float, float], ...],
) -> list[tuple[float, float]]:
    """Retourne la géométrie réelle de l'itinéraire OSRM, au format (latitude, longitude)."""
    coords_str = ";".join(f"{lng:.6f},{lat:.6f}" for lat, lng in ordered_coords)
    url = f"{OSRM_BASE_URL}/route/v1/driving/{coords_str}"
    try:
        response = requests.get(
            url,
            params={"overview": "full", "geometries": "geojson", "steps": "false"},
            headers=REQUEST_HEADERS,
            timeout=(8, 45),
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError("OSRM n'a pas pu fournir la géométrie routière de cette tournée.") from exc

    if payload.get("code") != "Ok" or not payload.get("routes"):
        raise RuntimeError(f"Impossible de tracer la tournée avec OSRM : {payload.get('code', 'erreur')}.")
    coordinates = payload["routes"][0]["geometry"]["coordinates"]
    if not coordinates:
        raise RuntimeError("OSRM a retourné une géométrie vide.")
    return [(float(lat), float(lng)) for lng, lat in coordinates]


# =============================================================================
# ALGORITHME GÉNÉTIQUE
# =============================================================================
def route_cost(
    chromosome: list[int],
    cost_matrix: np.ndarray,
    round_trip: bool = True,
) -> float:
    """Coût du circuit : dépôt 0 -> clients permutés -> dépôt si aller-retour."""
    if not chromosome:
        return 0.0
    total = float(cost_matrix[0, chromosome[0]])
    for i in range(len(chromosome) - 1):
        total += float(cost_matrix[chromosome[i], chromosome[i + 1]])
    if round_trip:
        total += float(cost_matrix[chromosome[-1], 0])
    return total


def order_crossover(parent1: list[int], parent2: list[int]) -> list[int]:
    """Order Crossover (OX), adapté aux chromosomes qui sont des permutations."""
    size = len(parent1)
    if size < 2:
        return parent1[:]
    start, end = sorted(random.sample(range(size), 2))
    child: list[int | None] = [None] * size
    child[start : end + 1] = parent1[start : end + 1]

    # OX canonique : parcourir le second parent à partir de end + 1,
    # puis remplir les cases libres du fils dans le même ordre circulaire.
    parent2_order = parent2[end + 1 :] + parent2[: end + 1]
    remaining = [gene for gene in parent2_order if gene not in child]
    empty_positions = list(range(end + 1, size)) + list(range(0, start))
    for pos, gene in zip(empty_positions, remaining):
        child[pos] = gene
    return [int(gene) for gene in child]


def mutate_inversion(chromosome: list[int], mutation_rate: float) -> list[int]:
    child = chromosome[:]
    if len(child) >= 2 and random.random() < mutation_rate:
        a, b = sorted(random.sample(range(len(child)), 2))
        child[a : b + 1] = reversed(child[a : b + 1])
    return child


def tournament_selection(
    population: list[list[int]],
    fitnesses: list[float],
    tournament_size: int = 3,
) -> list[int]:
    candidates = random.sample(range(len(population)), min(tournament_size, len(population)))
    winner = min(candidates, key=lambda idx: fitnesses[idx])
    return population[winner][:]


def run_genetic_algorithm(
    dist_matrix: np.ndarray,
    dur_matrix: np.ndarray,
    optimize_by: str,
    pop_size: int,
    generations: int,
    crossover_rate: float,
    mutation_rate: float,
    elitism_pct: float,
    round_trip: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Exécute le GA et enregistre la meilleure solution de G0 à Gfinal."""
    random.seed(seed)
    n_clients = dist_matrix.shape[0] - 1
    genes = list(range(1, n_clients + 1))
    primary_matrix = dist_matrix if optimize_by == "Distance (km)" else dur_matrix

    population = [random.sample(genes, n_clients) for _ in range(pop_size)]
    elite_count = min(pop_size, int(round(pop_size * elitism_pct / 100.0)))

    def score(individual: list[int]) -> float:
        return route_cost(individual, primary_matrix, round_trip)

    def evaluate(pop: list[list[int]]) -> tuple[list[float], list[float], list[float]]:
        primary = [score(ind) for ind in pop]
        distances = [route_cost(ind, dist_matrix, round_trip) for ind in pop]
        durations = [route_cost(ind, dur_matrix, round_trip) for ind in pop]
        return primary, distances, durations

    primary_scores, distances, durations = evaluate(population)
    initial_idx = min(range(pop_size), key=lambda i: primary_scores[i])
    initial_best_route = population[initial_idx][:]
    initial_best_distance = distances[initial_idx]
    initial_best_duration = durations[initial_idx]

    best_route = initial_best_route[:]
    best_primary = primary_scores[initial_idx]
    best_distance = initial_best_distance
    best_duration = initial_best_duration

    # Index 0 = génération initiale.
    best_dist_history = [best_distance]
    avg_dist_history = [float(np.mean(distances))]
    best_time_history = [best_duration]
    avg_time_history = [float(np.mean(durations))]
    best_primary_history = [best_primary]

    for _generation in range(1, generations + 1):
        ranked_indices = sorted(range(pop_size), key=lambda i: primary_scores[i])
        ranked_population = [population[i] for i in ranked_indices]
        ranked_scores = [primary_scores[i] for i in ranked_indices]

        next_population = [ind[:] for ind in ranked_population[:elite_count]]

        while len(next_population) < pop_size:
            parent1 = tournament_selection(population, primary_scores)
            parent2 = tournament_selection(population, primary_scores)
            if random.random() < crossover_rate:
                child = order_crossover(parent1, parent2)
            else:
                child = parent1[:]
            child = mutate_inversion(child, mutation_rate)
            next_population.append(child)

        population = next_population
        primary_scores, distances, durations = evaluate(population)
        current_idx = min(range(pop_size), key=lambda i: primary_scores[i])

        if primary_scores[current_idx] < best_primary:
            best_primary = primary_scores[current_idx]
            best_route = population[current_idx][:]
            best_distance = distances[current_idx]
            best_duration = durations[current_idx]

        # Courbes de la meilleure solution trouvée jusqu'à cette génération.
        best_dist_history.append(best_distance)
        best_time_history.append(best_duration)
        best_primary_history.append(best_primary)
        avg_dist_history.append(float(np.mean(distances)))
        avg_time_history.append(float(np.mean(durations)))

    return {
        "initial_best_route": initial_best_route,
        "initial_best_distance": initial_best_distance,
        "initial_best_duration": initial_best_duration,
        "best_route": best_route,
        "best_distance": best_distance,
        "best_duration": best_duration,
        "best_dist_history": best_dist_history,
        "avg_dist_history": avg_dist_history,
        "best_time_history": best_time_history,
        "avg_time_history": avg_time_history,
        "best_primary_history": best_primary_history,
    }


# =============================================================================
# CONSTRUCTION DES CARTES
# =============================================================================
def build_map(
    depot: dict[str, Any],
    clients: pd.DataFrame,
    route: list[int] | None = None,
    route_geometry: list[tuple[float, float]] | None = None,
    route_color: str = "#16A34A",
    route_label: str = "Tournée",
) -> folium.Map:
    locations = [(depot["lat"], depot["lng"])] + [
        (float(row.lat), float(row.lng)) for row in clients.itertuples()
    ]
    center = [float(np.mean([p[0] for p in locations])), float(np.mean([p[1] for p in locations]))]
    fmap = folium.Map(location=center, zoom_start=12, tiles="OpenStreetMap", control_scale=True)

    if route_geometry:
        folium.PolyLine(
            route_geometry,
            color=route_color,
            weight=5,
            opacity=0.9,
            tooltip=route_label,
        ).add_to(fmap)

    stop_order = {client_idx: order for order, client_idx in enumerate(route, start=1)} if route else {}

    for idx, row in enumerate(clients.itertuples(), start=1):
        label = f"Arrêt {stop_order[idx]}" if route else f"Client {idx}"
        folium.Marker(
            [float(row.lat), float(row.lng)],
            tooltip=f"{label} — {row.client}",
            popup=f"<b>{label}</b><br>{row.client}<br>{row.lat:.6f}, {row.lng:.6f}",
            icon=folium.Icon(color="blue", icon="user", prefix="fa"),
        ).add_to(fmap)

    folium.Marker(
        [depot["lat"], depot["lng"]],
        tooltip="Dépôt / départ / arrivée",
        popup=f"<b>{depot['name']}</b>",
        icon=folium.Icon(color="red", icon="home", prefix="fa"),
    ).add_to(fmap)
    folium.LayerControl(collapsed=True).add_to(fmap)
    return fmap


def current_signature(
    coords: tuple[tuple[float, float], ...],
    settings: dict[str, Any],
) -> str:
    payload = {"coords": coords, "settings": settings}
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def format_duration(minutes: float) -> str:
    total = max(0, int(round(minutes)))
    hours, mins = divmod(total, 60)
    return f"{hours}h {mins:02d}min" if hours else f"{mins} min"


# =============================================================================
# BARRE LATÉRALE : DONNÉES ET PARAMÈTRES
# =============================================================================
with st.sidebar:
    st.header("⚙️ Paramètres")

    depot_name = st.text_input("Nom du dépôt", value="Dépôt Casablanca")
    depot_lat = st.number_input("Latitude du dépôt", value=33.5928, format="%.6f")
    depot_lng = st.number_input("Longitude du dépôt", value=-7.5396, format="%.6f")
    depot = {"name": depot_name, "lat": float(depot_lat), "lng": float(depot_lng)}

    st.divider()
    data_mode = st.radio(
        "Mode de définition des clients",
        ["Placer sur la carte", "Importer un CSV", "Données de démonstration"],
    )

    n_clients = st.slider("Nombre de clients", min_value=5, max_value=14, value=8, step=1)

    uploaded = None
    if data_mode == "Importer un CSV":
        uploaded = st.file_uploader("Fichier CSV (colonnes lat, lng et client facultative)", type=["csv"])

    st.divider()
    st.subheader("Paramètres génétiques")
    pop_size = st.slider("Taille de la population", 20, 300, 100, 10)
    generations = st.slider("Nombre de générations", 10, 1000, 200, 10)
    crossover_rate = st.slider("Taux de crossover", 0.0, 1.0, 0.85, 0.05)
    mutation_rate = st.slider("Taux de mutation", 0.0, 1.0, 0.10, 0.01)
    elitism_pct = st.slider("Élitisme (%)", 0, 50, 10, 1)
    optimize_by = st.radio("Objectif", ["Distance (km)", "Driving Time (min)"])
    round_trip = st.checkbox("Retour obligatoire au dépôt", value=True)
    service_time_min = st.slider("Temps de service par client (min)", 0, 60, 5)
    random_seed = st.number_input("Graine aléatoire", min_value=0, max_value=999999, value=42, step=1)

    st.caption("Les matrices de coûts sont calculées exclusivement avec OSRM / OpenStreetMap. Aucun fallback à vol d'oiseau.")

# =============================================================================
# PRÉPARATION DES CLIENTS
# =============================================================================
clients_df: pd.DataFrame | None = None

if data_mode == "Placer sur la carte":
    if "map_clients" not in st.session_state:
        st.session_state.map_clients = []
    if "map_last_click" not in st.session_state:
        st.session_state.map_last_click = None

    # Le nombre de clients est modifiable : si on le réduit, on tronque la liste.
    if len(st.session_state.map_clients) > n_clients:
        st.session_state.map_clients = st.session_state.map_clients[:n_clients]

    st.subheader("1. Placez les clients sur la carte de Casablanca")
    st.write(f"Clients placés : **{len(st.session_state.map_clients)} / {n_clients}**")
    selection_map = folium.Map(location=CASA_CENTER, zoom_start=12, tiles="OpenStreetMap", control_scale=True)
    folium.Marker(
        [depot["lat"], depot["lng"]],
        tooltip="Dépôt",
        icon=folium.Icon(color="red", icon="home", prefix="fa"),
    ).add_to(selection_map)

    for i, point in enumerate(st.session_state.map_clients, start=1):
        folium.Marker(
            [point["lat"], point["lng"]],
            tooltip=f"Client {i}",
            popup=f"Client {i}",
            icon=folium.Icon(color="blue", icon="user", prefix="fa"),
        ).add_to(selection_map)

    map_result = st_folium(
        selection_map,
        height=520,
        use_container_width=True,
        key="client_selection_map",
        returned_objects=["last_clicked"],
    )
    clicked = map_result.get("last_clicked") if map_result else None
    if clicked:
        click_key = (round(float(clicked["lat"]), 6), round(float(clicked["lng"]), 6))
        if click_key != st.session_state.map_last_click:
            st.session_state.map_last_click = click_key
            if len(st.session_state.map_clients) < n_clients:
                st.session_state.map_clients.append({"lat": click_key[0], "lng": click_key[1]})
                st.session_state.pop("ga_results", None)
                st.rerun()

    controls1, controls2 = st.columns(2)
    with controls1:
        if st.button("↩️ Retirer le dernier client", disabled=not st.session_state.map_clients):
            st.session_state.map_clients.pop()
            # Conserver la signature du dernier clic pour ne pas réajouter
            # automatiquement le point mémorisé par st_folium au rerun.
            st.session_state.pop("ga_results", None)
            st.rerun()
    with controls2:
        if st.button("🗑️ Effacer les clients", disabled=not st.session_state.map_clients):
            st.session_state.map_clients = []
            # Ne pas remettre map_last_click à None : st_folium peut renvoyer
            # le dernier clic connu après le rerun et recréer un client.
            st.session_state.pop("ga_results", None)
            st.rerun()

    if len(st.session_state.map_clients) == n_clients:
        st.success("Tous les clients sont placés. Vous pouvez lancer l'optimisation.")
    else:
        st.info("Cliquez sur la carte pour ajouter les clients. Le dépôt est le point rouge.")

    if st.session_state.map_clients:
        clients_df = pd.DataFrame([
            {"client": f"Client {i + 1}", "lat": p["lat"], "lng": p["lng"]}
            for i, p in enumerate(st.session_state.map_clients)
        ])

elif data_mode == "Importer un CSV":
    if uploaded is None:
        st.info("Importez un fichier CSV contenant au minimum 5 clients.")
    else:
        try:
            csv_df = pd.read_csv(uploaded)
            csv_df.columns = [str(c).strip().lower() for c in csv_df.columns]
            rename = {}
            if "latitude" in csv_df.columns and "lat" not in csv_df.columns:
                rename["latitude"] = "lat"
            if "longitude" in csv_df.columns and "lng" not in csv_df.columns:
                rename["longitude"] = "lng"
            if "lon" in csv_df.columns and "lng" not in csv_df.columns:
                rename["lon"] = "lng"
            if "name" in csv_df.columns and "client" not in csv_df.columns:
                rename["name"] = "client"
            csv_df = csv_df.rename(columns=rename)
            clients_df = validate_clients(csv_df)
            if len(clients_df) < 5:
                st.error("Le CSV doit contenir au moins 5 clients valides.")
                clients_df = None
            elif len(clients_df) > 14:
                st.warning("Le fichier contient plus de 14 clients : seuls les 14 premiers seront utilisés.")
                clients_df = clients_df.iloc[:14].reset_index(drop=True)
            else:
                clients_df = clients_df.reset_index(drop=True)
        except Exception as exc:
            st.error(f"Fichier CSV invalide : {exc}")

elif data_mode == "Données de démonstration":
    demo_df = generate_casablanca_sample()
    clients_df = demo_df.iloc[:n_clients].reset_index(drop=True)

# =============================================================================
# APERÇU DES DONNÉES
# =============================================================================
if clients_df is not None and len(clients_df) >= 5:
    try:
        clients_df = validate_clients(clients_df)
    except Exception as exc:
        st.error(f"Coordonnées des clients invalides : {exc}")
        clients_df = None

if clients_df is not None:
    st.subheader("2. Points sélectionnés")
    col_map, col_table = st.columns([1.6, 1])
    with col_map:
        preview_map = build_map(depot, clients_df)
        st_folium(preview_map, height=400, use_container_width=True, returned_objects=[], key="preview_map")
    with col_table:
        st.dataframe(
            clients_df.rename(columns={"client": "Client", "lat": "Latitude", "lng": "Longitude"}),
            use_container_width=True,
            hide_index=True,
            height=400,
        )
    st.caption(f"{len(clients_df)} clients + 1 dépôt. Le premier point rouge représente le dépôt.")

# =============================================================================
# PARAMÈTRES DE CALCUL ET VALIDATION
# =============================================================================
depot_is_valid = (
    CASA_BOUNDS["lat_min"] <= depot["lat"] <= CASA_BOUNDS["lat_max"]
    and CASA_BOUNDS["lng_min"] <= depot["lng"] <= CASA_BOUNDS["lng_max"]
)
if not depot_is_valid:
    st.error("Les coordonnées du dépôt doivent se trouver dans la zone géographique de Casablanca.")

can_run = clients_df is not None and 5 <= len(clients_df) <= 14 and depot_is_valid
run_button = st.button(
    "🚀 Lancer l'algorithme génétique",
    type="primary",
    use_container_width=True,
    disabled=not can_run,
)

if not can_run:
    st.warning("Pour lancer le calcul, définissez entre 5 et 14 clients valides.")

if can_run:
    all_coords = tuple(
        [(float(depot["lat"]), float(depot["lng"]))]
        + [(float(row.lat), float(row.lng)) for row in clients_df.itertuples()]
    )
    settings = {
        "pop_size": pop_size,
        "generations": generations,
        "crossover_rate": crossover_rate,
        "mutation_rate": mutation_rate,
        "elitism_pct": elitism_pct,
        "optimize_by": optimize_by,
        "round_trip": round_trip,
        "seed": int(random_seed),
        "service_time_min": service_time_min,
    }
    active_signature = current_signature(all_coords, settings)

    if run_button:
        try:
            with st.spinner("Calcul des distances et durées routières réelles via OSRM..."):
                distance_matrix, duration_matrix = get_road_matrices(all_coords)

            with st.spinner("Exécution de l'algorithme génétique..."):
                results = run_genetic_algorithm(
                    dist_matrix=distance_matrix,
                    dur_matrix=duration_matrix,
                    optimize_by=optimize_by,
                    pop_size=pop_size,
                    generations=generations,
                    crossover_rate=crossover_rate,
                    mutation_rate=mutation_rate,
                    elitism_pct=elitism_pct,
                    round_trip=round_trip,
                    seed=int(random_seed),
                )

            st.session_state["ga_results"] = results
            st.session_state["ga_dist_matrix"] = distance_matrix
            st.session_state["ga_dur_matrix"] = duration_matrix
            st.session_state["ga_clients_snapshot"] = clients_df.copy()
            st.session_state["ga_depot_snapshot"] = depot.copy()
            st.session_state["ga_signature"] = active_signature
            st.session_state["ga_round_trip"] = round_trip
            st.session_state["ga_service_time"] = service_time_min
            st.session_state["ga_optimize_by"] = optimize_by
            st.session_state["ga_error"] = None

        except Exception as exc:
            st.session_state.pop("ga_results", None)
            st.session_state["ga_error"] = str(exc)
            st.error(f"Calcul interrompu : {exc}")

    if st.session_state.get("ga_error"):
        st.error(st.session_state["ga_error"])

    results_are_current = (
        "ga_results" in st.session_state
        and st.session_state.get("ga_signature") == active_signature
    )

    if "ga_results" in st.session_state and not results_are_current:
        st.warning(
            "Les paramètres ou les positions ont changé depuis le dernier calcul. "
            "Relancez l'algorithme pour obtenir des résultats correspondant aux données actuelles."
        )

    if results_are_current:
        res = st.session_state["ga_results"]
        snap_dist = st.session_state["ga_dist_matrix"]
        snap_dur = st.session_state["ga_dur_matrix"]
        snap_clients = st.session_state["ga_clients_snapshot"]
        snap_depot = st.session_state["ga_depot_snapshot"]
        snap_round_trip = st.session_state["ga_round_trip"]
        snap_service = st.session_state["ga_service_time"]
        objective = st.session_state["ga_optimize_by"]

        st.divider()
        st.header("3. Résultats de l'optimisation")

        initial_total_service = len(snap_clients) * snap_service
        initial_total_time = res["initial_best_duration"] + initial_total_service
        final_total_time = res["best_duration"] + initial_total_service
        saved_km = res["initial_best_distance"] - res["best_distance"]
        saved_pct = (
            100.0 * saved_km / res["initial_best_distance"]
            if res["initial_best_distance"] > 0 else 0.0
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Distance — génération 0", f"{res['initial_best_distance']:.2f} km")
        k2.metric("Distance — génération finale", f"{res['best_distance']:.2f} km")
        k3.metric("Amélioration de distance", f"{saved_km:.2f} km", f"{saved_pct:.1f} %")
        k4.metric("Générations exécutées", f"{len(res['best_dist_history']) - 1}")

        t1, t2, t3 = st.columns(3)
        t1.metric("Temps total initial", format_duration(initial_total_time))
        t2.metric("Temps total final", format_duration(final_total_time))
        t3.metric("Temps de conduite final", format_duration(res["best_duration"]))

        st.caption(
            f"Objectif optimisé : {objective}. "
            "Le temps total comprend le temps de conduite OSRM et le temps de service paramétré."
        )

        # Courbes : le point 0 correspond à la population initiale.
        st.subheader("4. Évolution au fil des générations")
        generations_axis = list(range(len(res["best_dist_history"])))
        tab_distance, tab_time = st.tabs(["📏 Distance (km)", "⏱️ Temps de conduite (min)"])

        with tab_distance:
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Scatter(
                x=generations_axis,
                y=res["avg_dist_history"],
                mode="lines",
                name="Distance moyenne de la population",
                line={"color": "#94A3B8", "dash": "dot", "width": 2},
            ))
            fig_dist.add_trace(go.Scatter(
                x=generations_axis,
                y=res["best_dist_history"],
                mode="lines",
                name="Meilleure distance trouvée",
                line={"color": "#059669", "width": 3},
            ))
            fig_dist.update_layout(
                xaxis_title="Génération",
                yaxis_title="Distance routière (km)",
                hovermode="x unified",
                template="plotly_white",
                height=380,
            )
            st.plotly_chart(fig_dist, use_container_width=True)

        with tab_time:
            fig_time = go.Figure()
            fig_time.add_trace(go.Scatter(
                x=generations_axis,
                y=res["avg_time_history"],
                mode="lines",
                name="Temps moyen de la population",
                line={"color": "#94A3B8", "dash": "dot", "width": 2},
            ))
            fig_time.add_trace(go.Scatter(
                x=generations_axis,
                y=res["best_time_history"],
                mode="lines",
                name="Temps de la meilleure solution",
                line={"color": "#2563EB", "width": 3},
            ))
            fig_time.update_layout(
                xaxis_title="Génération",
                yaxis_title="Temps de conduite (minutes)",
                hovermode="x unified",
                template="plotly_white",
                height=380,
            )
            st.plotly_chart(fig_time, use_container_width=True)

        def route_text(route: list[int]) -> str:
            labels = ["Dépôt"] + [f"C{i}" for i in route] + (["Dépôt"] if snap_round_trip else [])
            return " → ".join(labels)

        st.subheader("5. Comparaison des meilleurs chemins")
        route_col1, route_col2 = st.columns(2)
        with route_col1:
            st.markdown("**Meilleur chemin — Génération 0**")
            st.write(route_text(res["initial_best_route"]))
            st.metric("Distance", f"{res['initial_best_distance']:.2f} km")
            st.metric("Temps de conduite", format_duration(res["initial_best_duration"]))
        with route_col2:
            st.markdown("**Meilleur chemin — Génération finale**")
            st.write(route_text(res["best_route"]))
            st.metric("Distance", f"{res['best_distance']:.2f} km")
            st.metric("Temps de conduite", format_duration(res["best_duration"]))

        # Géométries OSRM : si le service échoue, on affiche les points mais jamais une fausse ligne droite.
        st.subheader("6. Itinéraires sur le réseau routier")
        map_col1, map_col2 = st.columns(2)

        def make_ordered_coords(route: list[int]) -> tuple[tuple[float, float], ...]:
            ordered = [(float(snap_depot["lat"]), float(snap_depot["lng"]))]
            for client_idx in route:
                row = snap_clients.iloc[client_idx - 1]
                ordered.append((float(row["lat"]), float(row["lng"])))
            if snap_round_trip:
                ordered.append((float(snap_depot["lat"]), float(snap_depot["lng"])))
            return tuple(ordered)

        with map_col1:
            st.markdown("**Génération 0**")
            try:
                initial_geometry = get_street_route_geometry(make_ordered_coords(res["initial_best_route"]))
                initial_map = build_map(
                    snap_depot, snap_clients, res["initial_best_route"],
                    initial_geometry, "#F97316", "Meilleur chemin génération 0",
                )
                st_folium(initial_map, height=430, use_container_width=True, returned_objects=[], key="initial_route_map")
            except Exception as exc:
                st.warning(f"Tracé routier indisponible pour la génération 0 : {exc}")
                st_folium(build_map(snap_depot, snap_clients), height=350, use_container_width=True,
                          returned_objects=[], key="initial_points_map")

        with map_col2:
            st.markdown("**Génération finale**")
            try:
                final_geometry = get_street_route_geometry(make_ordered_coords(res["best_route"]))
                final_map = build_map(
                    snap_depot, snap_clients, res["best_route"],
                    final_geometry, "#059669", "Meilleur chemin génération finale",
                )
                st_folium(final_map, height=430, use_container_width=True, returned_objects=[], key="final_route_map")
            except Exception as exc:
                st.warning(f"Tracé routier indisponible pour la génération finale : {exc}")
                st_folium(build_map(snap_depot, snap_clients), height=350, use_container_width=True,
                          returned_objects=[], key="final_points_map")

        # Tableau détaillé de la tournée finale.
        st.subheader("7. Détail de la tournée finale")
        itinerary = [{
            "Étape": 0,
            "Lieu": snap_depot["name"],
            "Distance du trajet (km)": 0.0,
            "Conduite (min)": 0.0,
            "Service (min)": 0,
            "Temps cumulé": "0 min",
        }]
        previous = 0
        cumulative = 0.0
        for stop_number, client_idx in enumerate(res["best_route"], start=1):
            row = snap_clients.iloc[client_idx - 1]
            leg_distance = float(snap_dist[previous, client_idx])
            leg_duration = float(snap_dur[previous, client_idx])
            cumulative += leg_duration + snap_service
            itinerary.append({
                "Étape": stop_number,
                "Lieu": row["client"],
                "Distance du trajet (km)": round(leg_distance, 2),
                "Conduite (min)": round(leg_duration, 1),
                "Service (min)": snap_service,
                "Temps cumulé": format_duration(cumulative),
            })
            previous = client_idx

        if snap_round_trip:
            return_distance = float(snap_dist[previous, 0])
            return_duration = float(snap_dur[previous, 0])
            cumulative += return_duration
            itinerary.append({
                "Étape": len(res["best_route"]) + 1,
                "Lieu": f"{snap_depot['name']} — retour",
                "Distance du trajet (km)": round(return_distance, 2),
                "Conduite (min)": round(return_duration, 1),
                "Service (min)": 0,
                "Temps cumulé": format_duration(cumulative),
            })

        st.dataframe(pd.DataFrame(itinerary), use_container_width=True, hide_index=True)

        history_df = pd.DataFrame({
            "Génération": generations_axis,
            "Meilleure distance (km)": res["best_dist_history"],
            "Distance moyenne (km)": res["avg_dist_history"],
            "Temps de conduite meilleur (min)": res["best_time_history"],
            "Temps de conduite moyen (min)": res["avg_time_history"],
        })
        st.download_button(
            "📥 Télécharger l'évolution des générations (CSV)",
            data=history_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="evolution_tsp_casablanca.csv",
            mime="text/csv",
        )

st.divider()
st.caption(
    "Données cartographiques © OpenStreetMap contributors. Routage et matrices de coûts via OSRM. "
    "Le serveur OSRM public est un service de démonstration soumis à des limites d'utilisation "
    "et à une disponibilité non garantie."
)
