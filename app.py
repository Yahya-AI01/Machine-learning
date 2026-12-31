import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
from dash import Dash, dcc, html, dash_table, Input, Output, ALL, ctx, no_update
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict

Y, K, W = "#FFD400", "#141200", "#FFFBE6"

# Modèle d'avant-tournoi : aucune colonne connue pendant la compétition
df = (pd.read_csv("data/squads_and_players.csv").drop(columns=["caps", "goals"])
      .merge(pd.read_csv("data/player_stats.csv")[["player_id", "goals", "assists", "minutes_played"]], on="player_id")
      .merge(pd.read_csv("data/teams.csv"), on="team_id"))
df["age"] = (pd.Timestamp("2026-06-11") - pd.to_datetime(df.date_of_birth)).dt.days / 365.25
for p in ["FWD", "MID", "DEF"]:
    df[p] = (df.position == p).astype(int)
X = ["age", "height_cm", "elo_rating", "fifa_ranking_pre_tournament", "FWD", "MID", "DEF"]
target = ((df.goals + df.assists) > 0).astype(int)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
df["proba"] = 100 * cross_val_predict(model, df[X], target, method="predict_proba",
                                      cv=StratifiedKFold(5, shuffle=True, random_state=42))[:, 1]
model.fit(df[X], target)
POSTES = {"FWD": "Attaquant", "MID": "Milieu", "DEF": "Défenseur", "GK": "Gardien"}
TEAMS = sorted(df.team_name.unique())
PLAYERS = [{"label": f"{r.player_name} ({r.team_name})", "value": r.player_id} for r in df.itertuples()]

def style(fig, height=380):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Archivo, sans-serif", color=K), margin=dict(l=40, r=20, t=40, b=40))
    return fig

def field(label, control):
    return html.Div([html.Label(label), control], className="field")

app = Dash(__name__, title="Radar des joueurs décisifs")
app.index_string = """<!DOCTYPE html><html lang="fr"><head>{%metas%}<title>{%title%}</title>{%css%}
<link href="https://fonts.googleapis.com/css2?family=Anton&family=Archivo:wght@400;700&display=swap" rel="stylesheet">
<style>
body{margin:0;background:#FFD400;color:#141200;font-family:Archivo,sans-serif}
main{max-width:1100px;margin:auto;padding:24px}
h1{font:400 clamp(44px,8vw,96px)/1.15 Anton,Impact,sans-serif;margin:0}
h2{font:400 30px Anton,Impact,sans-serif}
.panel{background:#FFFBE6;border:3px solid #141200;box-shadow:8px 8px 0 #141200;padding:20px;margin-top:20px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:24px}
.field{margin-bottom:22px} label{font-weight:700;display:block;margin-bottom:8px}
.score{background:#141200;color:#FFD400;text-align:center;padding:24px}
.score b{font:400 110px Anton,Impact,sans-serif;display:block}
.stage{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:24px;margin-top:20px}
.field-green{position:relative;height:680px;overflow:hidden;border:3px solid #141200;
 background:repeating-linear-gradient(#167a41 0 68px,#1b8a4b 68px 136px)}
.field-green>div{position:absolute;border:2px solid #fff;opacity:.8}
.half{left:0;right:0;top:50%}.circle{width:130px;height:130px;border-radius:50%;left:calc(50% - 67px);top:calc(50% - 67px)}
.box{left:22%;width:56%;height:14%}.box.top{top:-2px}.box.bottom{bottom:-2px}
.player{position:absolute;transform:translate(-50%,-50%);background:none;border:0;padding:0;cursor:pointer;
 display:flex;flex-direction:column;align-items:center;animation:drop .7s cubic-bezier(.2,1.5,.4,1) backwards}
.disc{width:54px;height:54px;border-radius:50%;background:#FFD400;border:3px solid #141200;display:grid;
 place-items:center;font:400 18px Anton,Impact,sans-serif;transition:scale .2s}
.player:hover .disc,.player:focus-visible .disc{scale:1.25;animation:pulse 1s infinite}
.name{color:#fff;font:700 12px Archivo,sans-serif;text-shadow:0 1px 3px #000;margin-top:4px}
.card{background:#141200;color:#FFD400;padding:24px;animation:slide .5s ease-out}
.bar{height:14px;background:#4a4520;margin-bottom:18px}.bar i{display:block;height:100%;background:#FFD400;animation:grow 1s ease-out}
h1{animation:slide .8s ease-out}.score b{animation:pop .45s ease-out}
@keyframes drop{from{opacity:0;translate:0 -220px;scale:2}}
@keyframes pulse{50%{box-shadow:0 0 0 12px rgba(255,212,0,.35)}}
@keyframes slide{from{opacity:0;translate:40px 0}}
@keyframes grow{from{width:0}}
@keyframes pop{50%{scale:1.2}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"""

simulator = html.Div([html.H2("Créez votre joueur"), html.Div([
    html.Div([
        field("Poste", dcc.RadioItems(id="pos", value="FWD", inline=True,
              options=[{"label": f" {v} ", "value": k} for k, v in POSTES.items()])),
        field("Âge", dcc.Slider(17, 43, 1, value=25, id="age", marks={17: "17", 30: "30", 43: "43"})),
        field("Taille (cm)", dcc.Slider(160, 205, 1, value=182, id="height", marks={160: "160", 182: "182", 205: "205"})),
        field("Équipe", dcc.Dropdown(TEAMS, TEAMS[0], id="team", clearable=False))]),
    html.Div(id="score", className="score")], className="grid")], className="panel")

duel = html.Div([html.H2("Le duel"), html.Div([
    dcc.Dropdown(PLAYERS, df.player_id.iloc[0], id="p1", clearable=False),
    dcc.Dropdown(PLAYERS, df.player_id.iloc[1], id="p2", clearable=False)], className="grid"),
    dcc.Loading(dcc.Graph(id="duel"), color=K)], className="panel")

surprise = df.assign(total=df.goals + df.assists, poste=df.position.map(POSTES))
scatter = style(px.scatter(surprise, x="proba", y="total", color="poste", hover_name="player_name",
    hover_data=["team_name"], labels={"proba": "Probabilité estimée (%)", "total": "Buts + passes", "poste": "Poste"},
    color_discrete_sequence=[K, "#D7263D", "#1B6CA8", "#0B7A53"]), 480)
hidden = df[target == 1].nsmallest(8, "proba")[["player_name", "team_name", "proba", "goals", "assists"]].round(0)
hidden.columns = ["Joueur", "Équipe", "Probabilité (%)", "Buts", "Passes"]

maps = html.Div([html.H2("La carte des surprises"),
    html.P("En haut à gauche : les joueurs que personne n’attendait. Survolez un point."),
    dcc.Graph(figure=scatter), html.H2("Les héros inattendus"),
    dash_table.DataTable(hidden.to_dict("records"), style_cell={"textAlign": "left", "padding": "8px",
        "fontFamily": "Archivo", "backgroundColor": W}, style_header={"backgroundColor": K, "color": Y},
        style_table={"overflowX": "auto"})], className="panel")

pitch = html.Div([html.H2("Le onze sur le terrain"), html.Div([
    dcc.Dropdown(TEAMS, "Morocco" if "Morocco" in TEAMS else TEAMS[0], id="xi-team", clearable=False),
    dcc.RadioItems(id="xi-mode", value="proba", inline=True, options=[
        {"label": " Selon le modèle ", "value": "proba"}, {"label": " Dans la réalité ", "value": "reel"}])],
    className="grid"), html.Div([html.Div(id="pitch"), html.Div(id="card", **{"aria-live": "polite"})], className="stage")], className="panel")

app.layout = html.Main([html.H1("Qui va faire la différence ?"),
    html.P("Coupe du monde 2026. Un exercice rétrospectif sur 1 248 joueurs, pas un outil de pari."),
    pitch, simulator, duel, maps])

@app.callback(Output("score", "children"), Input("pos", "value"), Input("age", "value"),
              Input("height", "value"), Input("team", "value"))
def simulate(pos, age, height, team):
    t = df[df.team_name == team].iloc[0]
    row = pd.DataFrame([[age, height, t.elo_rating, t.fifa_ranking_pre_tournament,
                         pos == "FWD", pos == "MID", pos == "DEF"]], columns=X).astype(float)
    p = 100 * model.predict_proba(row)[0, 1]
    rank = (df.proba < p).mean()
    return [html.Span("Chance d’être décisif"), html.B(f"{p:.0f} %", key=f"{p:.2f}"),
            html.Span(f"Au-dessus de {rank:.0%} des joueurs du tournoi")]

@app.callback(Output("duel", "figure"), Input("p1", "value"), Input("p2", "value"))
def fight(a, b):
    labels = ["Probabilité", "Force de l’équipe", "Taille", "Âge"]
    cols = ["proba", "elo_rating", "height_cm", "age"]
    fig = go.Figure()
    for pid, color in [(a, K), (b, "#D7263D")]:
        r = df[df.player_id == pid].iloc[0]
        v = [100 * (df[c] <= r[c]).mean() for c in cols]
        fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=labels + labels[:1], fill="toself",
            line_color=color, name=f"{r.player_name} : {r.goals} but(s), {r.assists} passe(s)"))
    fig.update_layout(transition=dict(duration=600), polar=dict(bgcolor=W, radialaxis=dict(range=[0, 100])), legend=dict(orientation="h"),
                      title="Position parmi tous les joueurs (100 = le plus élevé)")
    return style(fig, 430)

def squad_of(team):
    return df[df.team_name == team].assign(total=lambda d: d.goals + d.assists)

@app.callback(Output("pitch", "children"), Input("xi-team", "value"), Input("xi-mode", "value"))
def lineup(team, mode):
    squad, players, i = squad_of(team), [], 0
    order = ["proba"] if mode == "proba" else ["total", "minutes_played"]
    for pos, label, n, top in [("GK", "GB", 1, 90), ("DEF", "DEF", 4, 69), ("MID", "MIL", 3, 44), ("FWD", "ATT", 3, 18)]:
        best = squad[squad.position == pos].sort_values(order, ascending=False).head(n)
        for j, r in enumerate(best.itertuples()):
            players.append(html.Button(
                [html.Span(label, className="disc"), html.Span(r.player_name.split()[-1], className="name")],
                id={"type": "pl", "pid": int(r.player_id)}, className="player",
                title=r.player_name,
                style={"left": f"{100 * (j + 1) / (len(best) + 1)}%", "top": f"{top}%", "animationDelay": f"{i * 0.09}s"}))
            i += 1
    marks = [html.Div(className=c) for c in ["half", "circle", "box top", "box bottom"]]
    # la clé change avec la sélection : les joueurs rejouent leur entrée
    return html.Div(marks + players, className="field-green", key=f"{team}-{mode}")

@app.callback(Output("card", "children"), Input({"type": "pl", "pid": ALL}, "n_clicks"), Input("xi-team", "value"))
def card(clicks, team):
    squad = squad_of(team)
    clicked = isinstance(ctx.triggered_id if ctx.triggered else None, dict) and any(clicks)
    if clicked:
        r = squad[squad.player_id == ctx.triggered_id["pid"]].iloc[0]
    elif ctx.triggered and isinstance(ctx.triggered_id, dict):
        return no_update
    else:
        r = squad.sort_values(["total", "proba"], ascending=False).iloc[0]
    bars = [("Probabilité estimée", r.proba, f"{r.proba:.0f} %"),
            ("Minutes jouées", 100 * r.minutes_played / df.minutes_played.max(), f"{r.minutes_played:.0f}"),
            ("Buts + passes", 100 * r.total / (df.goals + df.assists).max(), f"{r.total}")]
    return html.Div([html.H2(r.player_name), html.P(f"{POSTES[r.position]}, {r.age:.0f} ans, {r.height_cm} cm")]
        + [html.Div([html.Label(f"{n} : {v}"), html.Div(html.I(style={"width": f"{w:.0f}%"}), className="bar")])
           for n, w, v in bars], className="card", key=f"{team}-{r.player_id}")

if __name__ == "__main__":
    app.run(debug=False)