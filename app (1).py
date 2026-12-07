import json
from itertools import islice

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Graph Theory in Recommendation System", page_icon="🗺️", layout="wide")

st.markdown("""
<style>
.stApp {background:#F3F8FE; color:#102A43;}
[data-testid="stSidebar"] {background:#DCEBFB;}
h1,h2,h3 {color:#0D47A1;}
.card {background:white; border-radius:14px; padding:20px; border-top:6px solid #1976D2;
       box-shadow:0 3px 12px rgba(13,71,161,.12); margin-bottom:16px; color:#102A43;}
.avatar {width:68px; height:68px; border-radius:50%; background:#1976D2; color:white;
         display:flex; align-items:center; justify-content:center; font-size:24px; font-weight:bold;}
/* backup: keep text readable even if the device uses dark mode */
[data-testid="stHeader"] {background:#F3F8FE;}
[data-testid="stHeader"] * {color:#102A43 !important;}
[data-testid="stSidebar"] *, [data-testid="stWidgetLabel"] *, [role="radiogroup"] label *,
[data-testid="stCheckbox"] label *, [data-testid="stMetric"] *, [data-testid="stCaptionContainer"] *,
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] td, [data-testid="stMarkdownContainer"] th,
.katex {color:#102A43 !important;}
[data-baseweb="select"] > div, [data-baseweb="popover"] ul {background:white !important;}
[data-baseweb="select"] *, [data-baseweb="popover"] li {color:#102A43 !important;}
[data-baseweb="tag"], [data-baseweb="tag"] * {background:#1976D2 !important; color:white !important;}
.stButton button {background:#1976D2 !important;}
.stButton button * {color:white !important;}
</style>
""", unsafe_allow_html=True)

# =====================================================================
# 1. DATA  (coordinates and road distances are approximate)
# =====================================================================
# name: (latitude, longitude, short code, interests)
CITIES = {
    "Serang":      (-6.120, 106.150, "SRG", ["History", "Beach"]),
    "Jakarta":     (-6.200, 106.817, "JKT", ["History", "Shopping", "Culinary"]),
    "Bogor":       (-6.595, 106.806, "BGR", ["Nature", "Culinary"]),
    "Bandung":     (-6.917, 107.619, "BDG", ["Nature", "Shopping", "Culinary"]),
    "Cirebon":     (-6.732, 108.552, "CBN", ["History", "Culinary"]),
    "Tasikmalaya": (-7.327, 108.220, "TSM", ["Nature"]),
    "Tegal":       (-6.869, 109.140, "TGL", ["Culinary", "Beach"]),
    "Purwokerto":  (-7.421, 109.234, "PWT", ["Nature", "Culinary"]),
    "Semarang":    (-6.967, 110.420, "SMG", ["History", "Culinary"]),
    "Yogyakarta":  (-7.796, 110.369, "YOG", ["History", "Beach", "Culinary"]),
    "Solo":        (-7.575, 110.824, "SLO", ["History", "Shopping", "Culinary"]),
    "Madiun":      (-7.630, 111.523, "MDN", ["Culinary"]),
    "Kediri":      (-7.848, 112.018, "KDR", ["History", "Nature"]),
    "Surabaya":    (-7.258, 112.752, "SBY", ["History", "Shopping", "Culinary"]),
    "Malang":      (-7.966, 112.633, "MLG", ["Nature", "Culinary"]),
    "Probolinggo": (-7.754, 113.216, "PBL", ["Nature"]),
    "Jember":      (-8.172, 113.700, "JBR", ["Nature", "Beach"]),
    "Banyuwangi":  (-8.219, 114.369, "BWI", ["Nature", "Beach"]),
}

# (city A, city B, approximate road distance in km)
ROADS = [
    ("Serang", "Jakarta", 85), ("Serang", "Bogor", 125),
    ("Jakarta", "Bogor", 60), ("Jakarta", "Bandung", 150), ("Jakarta", "Cirebon", 220),
    ("Bogor", "Bandung", 125),
    ("Bandung", "Cirebon", 130), ("Bandung", "Tasikmalaya", 115),
    ("Cirebon", "Tegal", 75), ("Cirebon", "Purwokerto", 140),
    ("Tasikmalaya", "Purwokerto", 150),
    ("Tegal", "Semarang", 165), ("Tegal", "Purwokerto", 110),
    ("Purwokerto", "Yogyakarta", 170), ("Purwokerto", "Semarang", 210),
    ("Semarang", "Yogyakarta", 130), ("Semarang", "Solo", 100), ("Semarang", "Surabaya", 350),
    ("Yogyakarta", "Solo", 65),
    ("Solo", "Madiun", 110),
    ("Madiun", "Surabaya", 170), ("Madiun", "Kediri", 85),
    ("Kediri", "Surabaya", 125), ("Kediri", "Malang", 100),
    ("Surabaya", "Malang", 95), ("Surabaya", "Probolinggo", 100),
    ("Malang", "Probolinggo", 95),
    ("Probolinggo", "Jember", 100), ("Probolinggo", "Banyuwangi", 190),
    ("Jember", "Banyuwangi", 105),
]

TEAM = [
    {"name": "Abyan Akbar", "id": "021202600018", "initials": "AA",
     "role": "Quality Assurance (QA) & Finalizer", "tasks": [
        "Tested the program in Google Colab to identify errors, bugs, and inconsistencies.",
        "Reviewed the output and functionality to ensure the program worked as intended.",
        "Used ChatGPT and Claude to assist in reviewing code, identifying potential errors, and improving program accuracy.",
        "Checked the consistency and completeness of the final project.",
        "Finalized the project documentation, formatting, and submission files to ensure they met academic requirements."]},
    {"name": "Angelique Marshanda Liustanto", "id": "021202600022", "initials": "AM",
     "role": "Project Coordinator", "tasks": [
        "Coordinating tasks and ensuring each member completed their assigned responsibilities.",
        "Managed the project workflow and monitored progress throughout the development process.",
        "Oversaw the overall development and integration of the Python program using Google Colab.",
        "Utilized ChatGPT and Claude to support problem-solving, review code, and explore improvements to the program.",
        "Reviewed the final results to ensure the project met its objectives and requirements."]},
    {"name": "Zery Apriliano Fernando", "id": "021202600046", "initials": "ZF",
     "role": "Python Developer & Code Implementation", "tasks": [
        "Developed and implemented the Python code using Google Colab.",
        "Built the main program logic and implemented the functionalities required for the project.",
        "Organized the code into clear and structured sections to improve readability and maintainability.",
        "Utilized ChatGPT and Claude as supporting tools to understand coding concepts, explore solutions, and improve code implementation.",
        "Worked on debugging and refining the program to ensure its functionality and accuracy."]}]

ROUTE_COLORS = ["#FF6D00", "#8E24AA", "#00897B", "#E53935", "#F9A825"]

# =====================================================================
# 2. GRAPH FUNCTIONS
# =====================================================================
def build_graph():
    G = nx.Graph()
    G.add_nodes_from(CITIES)
    G.add_weighted_edges_from(ROADS)
    return G

def path_length(G, path):
    return sum(G[a][b]["weight"] for a, b in zip(path, path[1:]))

def find_routes(G, start, end, k, via=None):
    """The k shortest routes without repeated cities, shortest first.
    If 'via' is given, keep only routes that pass through that city."""
    paths = nx.shortest_simple_paths(G, start, end, weight="weight")
    if via:
        paths = (p for p in paths if via in p)
    return list(islice(paths, k))

def travel_time(km, speed):
    minutes = round(km / speed * 60)
    return f"{minutes // 60} h {minutes % 60:02d} min"

def recommend(G, start, interests, method, k):
    """Recommend destination cities from a starting city."""
    dist, paths = nx.single_source_dijkstra(G, start, weight="weight")
    if method == "Personalized PageRank":
        # Shorter roads should be stronger links, so the link strength is 1 / distance
        H = G.copy()
        for _, _, d in H.edges(data=True):
            d["closeness"] = 1 / d["weight"]
        rank = nx.pagerank(H, alpha=0.85, weight="closeness",
                           personalization={n: 1 if n == start else 0 for n in H})
    rows = []
    for city, info in CITIES.items():
        matched = sorted(set(interests) & set(info[3]))
        if city == start or (interests and not matched):
            continue
        match = len(matched) / len(interests) if interests else 1
        if method == "Personalized PageRank":
            score = rank[city] * match
        else:  # Nearest: interest match divided by distance (per 100 km)
            score = match / (dist[city] / 100)
        rows.append({"City": city, "Matching interests": ", ".join(matched) or "-",
                     "Distance (km)": dist[city], "Shortest route": " → ".join(paths[city]),
                     "Score": round(score, 4)})
    return sorted(rows, key=lambda r: r["Score"], reverse=True)[:k]

# =====================================================================
# 3. PICTURES
# =====================================================================
def draw_graph(G, route=None):
    pos = {c: (v[1], v[0]) for c, v in CITIES.items()}   # real geographic position
    route = route or []
    route_edges = list(zip(route, route[1:]))
    fig, ax = plt.subplots(figsize=(18, 8), dpi=160)
    fig.patch.set_facecolor("#F3F8FE")
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#90BCEB", width=1.6)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=route_edges, edge_color="#FF6D00", width=4.5)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=900, edgecolors="white", linewidths=2,
                           node_color=["#FF6D00" if c in route else "#1565C0" for c in G])
    nx.draw_networkx_labels(G, pos, {c: CITIES[c][2] for c in G}, ax=ax,
                            font_size=8, font_color="white", font_weight="bold")
    nx.draw_networkx_edge_labels(G, pos, nx.get_edge_attributes(G, "weight"), ax=ax, font_size=8,
                                 rotate=False, bbox=dict(fc="white", ec="none", pad=1))
    ax.margins(0.04)
    ax.axis("off")
    fig.tight_layout()
    return fig

# =====================================================================
# 4. MAP  (Leaflet: street map, route lines, zoom, tilted 3D-style view)
# =====================================================================
MAP_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<link href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" rel="stylesheet">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 body{margin:0;font-family:Arial,sans-serif}
 #wrap{height:600px;overflow:hidden;border-radius:14px;background:#4F96DD;position:relative}
 #map{height:600px;background:#A9CEF4;transition:transform .5s}
 #map.tilt{transform:perspective(1100px) rotateX(32deg) scale(1.12)}
 .city{background:white;color:#0D2B55;border:1px solid #1976D2;font-weight:bold;font-size:11px;padding:1px 4px}
 .km{background:#0D2B55;color:white;border:0;font-size:11px;padding:1px 5px}
 .km:before{display:none}
 #bar{position:absolute;bottom:12px;left:10px;z-index:1000}
 button{background:#0D47A1;color:white;border:2px solid white;border-radius:6px;padding:7px 11px;margin-right:4px;cursor:pointer}
</style></head><body>
<div id="wrap"><div id="map"></div>
<div id="bar"><button id="b3">3D tilt</button><button id="b2">Flat</button><button id="home">Show all Java</button><button id="zr">Zoom to route</button></div></div>
<script>
const DATA = __DATA__;
const map = L.map('map', {zoomSnap:0.25});
const java = [[-8.75,105.7],[-5.85,114.6]];
map.fitBounds(java);
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}',
  {maxZoom:18, attribution:'Tiles &copy; Esri and its data providers'}).addTo(map);

// all road links in the graph
DATA.roads.forEach(r => L.polyline(r.coords, {color:'#1565C0', weight:2.5, opacity:0.75, dashArray:'6 6'})
  .bindTooltip(r.label, {sticky:true}).addTo(map));

// compared routes (the highlighted one is drawn last, on top)
let main = null;
DATA.routes.slice().reverse().forEach(r => {
  if (r.main) L.polyline(r.coords, {color:'white', weight:11, opacity:1}).addTo(map);
  const line = L.polyline(r.coords, {color:r.color, weight:r.main?7:4, opacity:r.main?1:0.85}).addTo(map);
  if (r.main) main = line;
});
DATA.km.forEach(s => L.tooltip({permanent:true, direction:'center', className:'km'})
  .setLatLng(s.at).setContent(s.text).addTo(map));

DATA.cities.forEach(c => L.circleMarker([c.lat,c.lon],
    {radius:8, color:'white', weight:3, fillColor:c.color, fillOpacity:1})
  .bindTooltip(c.name, {permanent:true, direction:'bottom', offset:[0,8], className:'city'})
  .bindPopup('<b>'+c.name+'</b><br>'+c.info).addTo(map));

const el = document.getElementById('map');
document.getElementById('b3').onclick = () => el.classList.add('tilt');
document.getElementById('b2').onclick = () => el.classList.remove('tilt');
document.getElementById('home').onclick = () => map.fitBounds(java);
document.getElementById('zr').onclick = () => { if (main) map.fitBounds(main.getBounds(), {padding:[40,40]}); };
new ResizeObserver(() => { map.invalidateSize(); }).observe(el);
setTimeout(() => { map.invalidateSize(); map.fitBounds(java); }, 300);
</script></body></html>"""

def show_map(routes=(), highlight=()):
    """routes: list of (path, colour); the first one is highlighted."""
    def point(c):
        return [CITIES[c][0], CITIES[c][1]]      # Leaflet uses [latitude, longitude]
    km = {(a, b): d for a, b, d in ROADS}
    km.update({(b, a): d for a, b, d in ROADS})
    main_path = routes[0][0] if routes else []
    data = {
        "cities": [{"name": c, "lat": v[0], "lon": v[1], "info": ", ".join(v[3]),
                    "color": "#FF6D00" if c in main_path or c in highlight else "#0D47A1"}
                   for c, v in CITIES.items()],
        "roads": [{"coords": [point(a), point(b)], "label": f"{a} - {b}: {d} km"} for a, b, d in ROADS],
        "routes": [{"coords": [point(c) for c in p], "color": col, "main": i == 0}
                   for i, (p, col) in enumerate(routes)],
        "km": [{"at": [(CITIES[a][0] + CITIES[b][0]) / 2, (CITIES[a][1] + CITIES[b][1]) / 2],
                "text": f"{km[(a, b)]} km"} for a, b in zip(main_path, main_path[1:])],
    }
    html = MAP_HTML.replace("__DATA__", json.dumps(data))
    if hasattr(st, "iframe"):            # newer Streamlit versions
        st.iframe(html, height=620)
    else:                                # older Streamlit versions
        components.html(html, height=620)
    st.caption("Scroll or use + / - to zoom, drag to move. Use Flat view for accurate clicking and dragging. "
               "Lines show graph connections, not the exact shape of the road.")

# =====================================================================
# 5. PAGES
# =====================================================================
G = build_graph()
names = list(CITIES)

st.title("🗺️ Applications of Graph Theory in Recommendation System")
st.caption("Case study: travel routes and destination recommendations on Java Island")

page = st.sidebar.radio("Menu", ["👥 Team Profiles", "🧭 Java Route Finder", "⭐ Recommendation",
                                 "🕸️ Graph", "🎬 Bipartite Graph", "💙 Conclusion"])

if page == "🧭 Java Route Finder":
    st.header("Java Route Finder")
    c1, c2, c3 = st.columns(3)
    start = c1.selectbox("From", names, index=names.index("Surabaya"))
    end = c2.selectbox("To", names, index=names.index("Bandung"))
    via = c3.selectbox("Pass through (optional)", ["Any"] + [n for n in names if n not in (start, end)])
    c4, c5 = st.columns(2)
    k = c4.slider("Number of routes to compare", 1, 5, 3)
    speed = c5.slider("Average speed (km/h)", 30, 100, 60)

    if start == end:
        st.warning("Please choose two different cities.")
    else:
        paths = find_routes(G, start, end, k, None if via == "Any" else via)
        if not paths:
            st.warning("No route found.")
            st.stop()
        lengths = [path_length(G, p) for p in paths]
        labels = [f"Route {i + 1}" for i in range(len(paths))]

        if via == "Any":
            dijkstra = nx.dijkstra_path(G, start, end, weight="weight")
            st.success(f"✅ Shortest route (Dijkstra): {' → '.join(dijkstra)} = "
                       f"{path_length(G, dijkstra)} km, about {travel_time(path_length(G, dijkstra), speed)}")
        else:
            st.success(f"✅ Shortest route through {via}: {' → '.join(paths[0])} = {lengths[0]} km, "
                       f"about {travel_time(lengths[0], speed)}")

        chosen = st.radio("Highlight on map", labels, horizontal=True)
        order = [labels.index(chosen)] + [i for i in range(len(paths)) if labels[i] != chosen]
        show_all = st.checkbox("Show all routes on the map", value=True)
        show_map([(paths[i], ROUTE_COLORS[i]) for i in (order if show_all else order[:1])])
        legend = " ".join(f"<span style='color:{ROUTE_COLORS[i]};font-size:20px'>●</span> {labels[i]}&emsp;"
                          for i in range(len(paths)))
        st.markdown(legend, unsafe_allow_html=True)

        st.subheader("Route comparison")
        table = pd.DataFrame({
            "Route": labels,
            "Path": [" → ".join(p) for p in paths],
            "Stops in between": [len(p) - 2 for p in paths],
            "Distance (km)": lengths,
            "Extra vs shortest (km)": [d - lengths[0] for d in lengths],
            "Estimated time": [travel_time(d, speed) for d in lengths],
        })
        st.dataframe(table, hide_index=True)
        st.bar_chart(table, x="Route", y="Distance (km)", color="#1976D2")

        st.subheader(f"Step by step: {chosen}")
        p = paths[labels.index(chosen)]
        total = 0
        for n, (a, b) in enumerate(zip(p, p[1:]), 1):
            total += G[a][b]["weight"]
            st.write(f"{n}. {a} → {b}: {G[a][b]['weight']} km (total {total} km)")
        st.caption("Distances are approximate. Time ignores traffic, tolls and rest stops.")

elif page == "⭐ Recommendation":
    st.header("Destination Recommendation")
    c1, c2 = st.columns(2)
    start = c1.selectbox("I am in", names, index=names.index("Surabaya"))
    interests = c2.multiselect("I like", sorted({t for v in CITIES.values() for t in v[3]}), default=["Nature"])
    method = st.radio("Method", ["Nearest (Dijkstra)", "Personalized PageRank"], horizontal=True)
    k = st.slider("Number of recommendations", 1, 8, 3)
    rows = recommend(G, start, interests, method, k)
    if rows:
        st.success(f"⭐ Top recommendation: {rows[0]['City']} ({rows[0]['Distance (km)']} km)")
        best = nx.dijkstra_path(G, start, rows[0]["City"], weight="weight")
        show_map([(best, ROUTE_COLORS[0])], highlight=[r["City"] for r in rows])
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("No city matches. Try other interests.")

elif page == "🕸️ Graph":
    st.header("Weighted Graph of Java Cities")
    c1, c2 = st.columns(2)
    start = c1.selectbox("From", names, index=names.index("Surabaya"))
    end = c2.selectbox("To", names, index=names.index("Bandung"))
    path = nx.dijkstra_path(G, start, end, weight="weight")
    st.write(f"**Shortest path:** {' → '.join(path)} ({path_length(G, path)} km)")
    fig = draw_graph(G, path)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("  |  ".join(f"{v[2]} = {c}" for c, v in CITIES.items()))
    st.subheader("Types of Graphs in Discrete Mathematics")

    def small_graph(edges, loops=()):
        from matplotlib.patches import FancyArrowPatch, Circle
        pos = {"A": (0, 1), "B": (2, 1), "C": (2, -0.4), "D": (0, -0.4)}
        fig, ax = plt.subplots(figsize=(5, 3.8), dpi=150)
        for a, b, bend in edges:
            ax.add_patch(FancyArrowPatch(pos[a], pos[b], connectionstyle=f"arc3,rad={bend}",
                                         arrowstyle="-", color="#1976D2", linewidth=2.5))
        for v in loops:
            x, y = pos[v]
            up = 1 if y > 0 else -1
            ax.add_patch(Circle((x, y + 0.27 * up), 0.27, fill=False, color="#FF6D00", linewidth=2.5))
        for v, (x, y) in pos.items():
            ax.scatter(x, y, s=700, color="#0D47A1", zorder=3)
            ax.text(x, y, v, color="white", ha="center", va="center", fontweight="bold", zorder=4)
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(-1.1, 1.7)
        ax.set_aspect("equal")
        ax.axis("off")
        st.columns(2)[0].pyplot(fig)
        plt.close(fig)

    square = [("A", "B", 0), ("B", "C", 0), ("C", "D", 0), ("D", "A", 0), ("A", "C", 0)]
    double = [("A", "B", 0.3), ("A", "B", -0.3), ("B", "C", 0), ("C", "D", 0.3),
              ("C", "D", -0.3), ("D", "A", 0)]

    st.markdown("### 1. Simple Graph")
    small_graph(square)
    st.write("A **simple graph** has **no loops** and **no multiple edges**. There is at most one edge "
             "between two different vertices. In this picture: deg(A)=3, deg(B)=2, deg(C)=3, deg(D)=2.")
    st.info("Our Java city graph is a simple graph. It is also weighted (km) and undirected.")

    st.markdown("### 2. Multigraph")
    small_graph(double)
    st.write("A **multigraph** allows **multiple edges** (two or more edges between the same pair of "
             "vertices), but **no loops**. Here A-B and C-D each have two edges. "
             "deg(A)=3, deg(B)=3, deg(C)=3, deg(D)=3.")
    st.write("Example: two different roads that connect the same two cities.")

    st.markdown("### 3. Pseudograph")
    small_graph(double, loops=["A", "C"])
    st.write("A **pseudograph** allows **loops** (an edge from a vertex to itself) and also "
             "**multiple edges**. A loop adds **2** to the degree. Here A and C have loops: "
             "deg(A)=5, deg(B)=3, deg(C)=5, deg(D)=3.")
    st.write("Example: a round-trip tour route that starts and ends in the same city.")

    st.markdown("""
| Type | Multiple edges allowed? | Loops allowed? |
|---|---|---|
| Simple graph | No | No |
| Multigraph | Yes | No |
| Pseudograph | Yes | Yes |
""")
    st.latex(r"\text{Handshaking theorem (undirected graph): } \sum_{v\in V}\deg(v)=2|E|")

elif page == "🎬 Bipartite Graph":
    st.header("Bipartite Graph: Users and Movie Genres")
    likes = {"Andi": ["Action", "Comedy"], "Budi": ["Comedy", "Romance"],
             "Citra": ["Romance", "Animation"], "Dewi": ["Action", "Horror"]}
    genres = ["Action", "Comedy", "Romance", "Animation", "Horror"]
    movies = {"Movie A": "Action", "Movie B": "Comedy", "Movie C": "Romance",
              "Movie D": "Animation", "Movie E": "Horror"}
    user = st.selectbox("Choose a user", list(likes))

    B = nx.Graph()
    B.add_nodes_from(likes)
    B.add_nodes_from(genres)
    B.add_edges_from((u, g) for u, gs in likes.items() for g in gs)

    pos = {u: (0, 3.6 - i * 1.2) for i, u in enumerate(likes)}
    pos.update({g: (3, 4 - i * 1.1) for i, g in enumerate(genres)})
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    for a, b in B.edges():
        mine = user in (a, b)
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], zorder=1,
                color="#FF6D00" if mine else "#90BCEB", linewidth=3.5 if mine else 1.8)
    for v, (x, y) in pos.items():
        is_user = v in likes
        ax.scatter(x, y, s=600, zorder=2, color="#0D47A1" if is_user else "#42A5F5")
        ax.text(x - 0.2 if is_user else x + 0.2, y, v, va="center",
                ha="right" if is_user else "left", fontsize=12)
    ax.text(0, 4.7, "Set U: Users", ha="center", fontweight="bold", color="#0D47A1")
    ax.text(3, 4.7, "Set V: Genres", ha="center", fontweight="bold", color="#0D47A1")
    ax.set_xlim(-1.2, 4.4)
    ax.set_ylim(-0.8, 5.1)
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Explanation")
    st.write("A **bipartite graph** is a graph whose vertices can be split into two separate sets, "
             "U and V, where every edge connects a vertex in U to a vertex in V. There are no edges "
             "inside the same set. Here U is the users and V is the movie genres. An edge means "
             "the user likes that genre.")
    st.write(f"**Vertices:** {B.number_of_nodes()} • **Edges:** {B.number_of_edges()} • "
             f"**Degree of {user}:** {B.degree(user)} • **Is it bipartite?** "
             f"{'Yes' if nx.is_bipartite(B) else 'No'}")

    st.subheader("Adjacency matrix (users × genres)")
    st.dataframe(pd.DataFrame([[int(B.has_edge(u, g)) for g in genres] for u in likes],
                              index=list(likes), columns=genres))
    st.write("1 = the user likes the genre, 0 = no edge.")

    st.subheader(f"Movie recommendation for {user}")
    matches = [f"{m} ({g})" for m, g in movies.items() if g in likes[user]]
    st.success("Matches your genres: " + ", ".join(matches))
    st.write("**Discover something new** using paths: you → shared genre → similar user → new genre")
    for other in likes:
        for shared in sorted(set(likes[user]) & set(likes[other])):
            if other != user:
                for new in sorted(set(likes[other]) - set(likes[user])):
                    film = next(m for m, g in movies.items() if g == new)
                    st.write(f"• {user} → {shared} → {other} → {new}: try **{film}**")
    st.caption("Users, likes and movie names are made-up examples.")

elif page == "💙 Conclusion":
    st.header("Conclusion")
    st.markdown("<div class='card' style='font-size:18px;line-height:1.7'>"
                "<p>We use a Bipartite Graph because it allows us to represent relationships between "
                "two distinct sets of vertices in a clear and organized way. By separating these sets, "
                "we can easily identify the connections between them, analyze their relationships, and "
                "determine how they interact.</p></div>", unsafe_allow_html=True)
    st.markdown("<div class='card' style='text-align:center'>"
                "<div style='font-size:60px'>🐻🍿🎬💙</div>"
                "<h3>Thank you for watching our graph story!</h3>"
                "<p style='font-size:18px'>Every vertex needs a connection, and we're happy "
                "we connected with you ✨<br>Our recommendation: give this team a big smile 😊</p></div>",
                unsafe_allow_html=True)
    if st.button("🎈 Click for a surprise"):
        st.balloons()

else:
    import base64
    import os
    st.header("Team Profiles")
    # look for photos next to app.py, including inside folders
    app_folder = os.path.dirname(os.path.abspath(__file__))
    photos = [os.path.join(folder, f) for folder, _, found in os.walk(app_folder) for f in found
              if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    photos.sort(key=lambda p: (len(os.path.basename(p)), p))      # "abyan.jpeg" before "abyan (1).jpeg"
    for m in TEAM:
        first = m["name"].split()[0].lower()          # abyan, angelique, zery
        picture = f"<div class='avatar'>{m['initials']}</div>"   # used if there is no photo
        match = next((p for p in photos if os.path.basename(p).lower().startswith(first)), None)
        if match:
            ext = match.lower().rsplit(".", 1)[1]
            kind = "jpeg" if ext == "jpg" else ext
            with open(match, "rb") as img:
                data = base64.b64encode(img.read()).decode()
            picture = (f"<img src='data:image/{kind};base64,{data}' style='width:150px;height:150px;"
                       "border-radius:50%;object-fit:cover;border:4px solid #1976D2'>")
        items = "".join(f"<li>{t}</li>" for t in m["tasks"])
        st.markdown(f"<div class='card'>{picture}<h3>{m['name']}</h3>"
                    f"<p><b>Student ID:</b> {m['id']}<br><b>Role:</b> {m['role']}</p>"
                    f"<b>Contributions:</b><ul>{items}</ul></div>", unsafe_allow_html=True)
