/* Dashboard MyWafacash — client (etapes P9-3 et P9-5).
 *
 * Chaine :  navigateur -> /api/* (relais Flask) -> API P9-2 -> SQL Server
 *
 * Ce fichier ne calcule AUCUNE valeur metier. Il ne recalcule ni le reel, ni la
 * prevision, ni le profil ; il ne reconstruit aucun creneau horaire ; il
 * n'invente aucune donnee. Il recoit du JSON, le met en forme pour l'ecran, et
 * l'affiche.
 *
 * REGLE CENTRALE, non negociable (contrat §20, demande §15)
 * ---------------------------------------------------------
 * `null` signifie ABSENCE de donnee, `0` signifie zero MESURE. Les deux ne
 * doivent jamais se confondre a l'ecran. Ce fichier n'utilise donc nulle part
 * `Number(null)`, `valeur || 0` ni `valeur ?? 0` sur une valeur de serie :
 * chacune de ces trois ecritures transformerait une absence en zero.
 *
 * Chart.js sait representer l'absence : un `null` dans `data` interrompt la
 * courbe (avec `spanGaps: false`), alors qu'un `0` la fait toucher l'axe. C'est
 * exactement la distinction demandee, et c'est pourquoi les `null` de l'API
 * sont transmis TELS QUELS au graphique.
 *
 * Vue principale (etape P9-5)
 * ---------------------------
 * La vue par defaut n'est plus la journee de 96 creneaux, mais LE PROCHAIN
 * CRENEAU A PREDIRE : ses 8 occurrences precedentes du meme jour de semaine,
 * son profil, son unique prediction, et son reel des qu'il est clos et traite.
 *
 * Le creneau cible est designe par l'API a partir du WATERMARK du batch. Ce
 * fichier ne le calcule pas et n'appelle jamais `new Date()` pour decider quel
 * creneau est en cours : pendant une demonstration, l'horloge de la machine et
 * le temps simule du scenario ne coincident pas, et c'est le temps simule qui
 * fait foi. La seule utilisation de l'horloge locale reste l'affichage du
 * bandeau de date en entete, qui n'entre dans aucune decision metier.
 */

(function () {
    "use strict";

    // ------------------------------------------------------------------ DOM

    const elements = {
        enteteDate: document.getElementById("entete-date"),
        produit: document.getElementById("filtre-produit"),
        plage: document.getElementById("filtre-plage"),
        date: document.getElementById("filtre-date"),
        rafraichir: document.getElementById("bouton-rafraichir"),
        titre: document.getElementById("graphique-titre"),
        legende: document.getElementById("graphique-legende"),
        canevas: document.getElementById("graphique"),
        etat: document.getElementById("graphique-etat"),
        etatTitre: document.getElementById("etat-titre"),
        etatDetail: document.getElementById("etat-detail"),
        mention: document.getElementById("mention-perimetre"),
        horodatage: document.getElementById("pied-horodatage"),
        // Vue creneau (P9-5).
        creneauTitre: document.getElementById("creneau-titre"),
        creneauDate: document.getElementById("creneau-date"),
        creneauEtat: document.getElementById("creneau-etat"),
        creneauPrediction: document.getElementById("creneau-prediction"),
        creneauPredictionNote: document.getElementById("creneau-prediction-note"),
        creneauReel: document.getElementById("creneau-reel"),
        creneauReelLibelle: document.getElementById("creneau-reel-libelle"),
        creneauReelNote: document.getElementById("creneau-reel-note"),
        creneauProfil: document.getElementById("creneau-profil"),
        creneauProfilNote: document.getElementById("creneau-profil-note"),
        dateActive: document.getElementById("filtre-date-active"),
    };

    // Couleurs lues depuis le CSS : la palette reste definie a UN seul endroit.
    const styles = getComputedStyle(document.documentElement);
    const couleur = (nom) => styles.getPropertyValue(nom).trim();

    const COULEURS = {
        prediction: couleur("--serie-prediction") || "#5b8ff9",
        predictionAire: couleur("--serie-prediction-aire") || "rgba(91,143,249,0.18)",
        reel: couleur("--serie-reel") || "#2f5fd0",
        profil: couleur("--serie-profil") || "#e06b56",
        mm4: couleur("--serie-mm4") || "#d9950b",
        texte: couleur("--text-muted") || "#8b91a1",
        bordure: couleur("--border-color") || "#e3e6ec",
        bandeCreneau: couleur("--bande-creneau") || "rgba(91,143,249,0.10)",
    };

    /** Etat courant : le dernier JSON recu, et le graphique vivant. */
    let graphique = null;
    let produits = [];
    let derniereReponse = null;
    /** Jeton de course : seule la reponse de la demande la plus recente est
     *  affichee. Sans cela, deux changements rapides de produit peuvent
     *  s'afficher dans le desordre et montrer les donnees du mauvais produit. */
    let jetonDemande = 0;

    // -------------------------------------------------------------- OUTILS

    /** `true` si la valeur est reellement absente. Un `0` n'est PAS absent. */
    function estAbsent(valeur) {
        return valeur === null || valeur === undefined;
    }

    /** Date du jour au format `AAAA-MM-JJ`, en heure LOCALE.
     *  `toISOString()` convertirait en UTC et pourrait reculer d'un jour. */
    function dateLocaleIso(date) {
        const mois = String(date.getMonth() + 1).padStart(2, "0");
        const jour = String(date.getDate()).padStart(2, "0");
        return `${date.getFullYear()}-${mois}-${jour}`;
    }

    /** « mercredi 1 avril 2026 », comme le badge de la capture. */
    function dateEnToutesLettres(date) {
        return date.toLocaleDateString("fr-FR", {
            weekday: "long", day: "numeric", month: "long", year: "numeric",
        });
    }

    /** `HH:MM` a partir d'un horodatage ISO fourni PAR L'API.
     *
     *  Les heures ne sont jamais deduites du `plage_horaire_id` : le contrat
     *  (§20.4) interdit d'afficher ce numero nu et impose d'utiliser
     *  `heure_debut` / `heure_fin`, qui sont stockes et non ambigus. Un
     *  `slot 2 = 00:15` fabrique ici serait faux a la maille `heure`. */
    function heureCourte(iso) {
        if (estAbsent(iso)) { return null; }
        const heure = iso.split("T")[1];
        return heure ? heure.slice(0, 5) : null;
    }

    /** `JJ/MM` a partir d'une date ISO `AAAA-MM-JJ` SERVIE PAR L'API.
     *
     *  Decoupage de chaine, jamais `new Date()` : construire un objet Date
     *  depuis `"2026-05-18"` le lit en UTC, puis `getDate()` le relit en heure
     *  locale, ce qui recule d'un jour a l'ouest de Greenwich. L'axe afficherait
     *  alors le 17/05 pour une occurrence que l'API a datee du 18. Le
     *  decoupage n'a pas ce defaut : il ne convertit rien.
     *
     *  Aucune date n'est CALCULEE ici — ni deduite d'« aujourd'hui », ni
     *  reculee de k semaines. Les neuf dates de l'axe viennent toutes de la
     *  reponse API (`historique[].date` et `date_plage`), qui sont les memes
     *  que celles ayant servi a lire la base. */
    function dateCourte(iso) {
        if (estAbsent(iso)) { return null; }
        const parties = String(iso).split("T")[0].split("-");
        if (parties.length < 3) { return null; }
        return `${parties[2]}/${parties[1]}`;
    }

    /** Libelle d'abscisse d'un point de serie, selon la maille. */
    function libelleAbscisse(point, niveau) {
        if (niveau === "jour") { return "Journée"; }
        const debut = heureCourte(point.heure_debut);
        return debut === null ? "—" : debut;
    }

    /** Serie triee par ordre CHRONOLOGIQUE, pour l'affichage seulement.
     *
     *  L'API construit sa reponse a partir du reel, puis AJOUTE a la fin les
     *  creneaux prevus sans reel (contrat §7). Cet ordre est correct pour un
     *  transport de donnees, mais il place par exemple le creneau de 08h00
     *  apres celui de 09h30 : l'axe des abscisses reculerait dans le temps.
     *
     *  Le tri ne modifie AUCUNE valeur, n'ajoute ni ne retire aucun point : il
     *  ne fait que remettre les points recus dans l'ordre ou un axe temporel
     *  doit les lire. A la maille `jour`, `heure_debut` est `null` pour l'unique
     *  point et l'ordre est inchange. */
    function trierParTemps(series) {
        return series.slice().sort((a, b) => {
            if (estAbsent(a.heure_debut) || estAbsent(b.heure_debut)) { return 0; }
            return a.heure_debut < b.heure_debut ? -1 : (a.heure_debut > b.heure_debut ? 1 : 0);
        });
    }

    /** Nombre affichable : arrondi D'AFFICHAGE uniquement.
     *  L'API transmet la prediction non arrondie (contrat §20.2) ; l'arrondi
     *  est une decision d'ecran et ne modifie aucune donnee stockee. Les
     *  valeurs affichees representent un nombre de transactions : elles sont
     *  arrondies a l'entier le plus proche (Math.round), jamais tronquees. */
    function nombreAffiche(valeur) {
        if (estAbsent(valeur)) { return "—"; }
        return Math.round(Number(valeur)).toLocaleString("fr-FR");
    }

    // --------------------------------------------------------------- ETATS

    function afficherEtat(titre, detail, estErreur) {
        elements.etatTitre.textContent = titre;
        elements.etatDetail.textContent = detail || "";
        elements.etat.classList.toggle("etat--erreur", Boolean(estErreur));
        elements.etat.hidden = false;
    }

    function masquerEtat() {
        elements.etat.hidden = true;
    }

    // ------------------------------------------------------------- RESEAU

    /** Appel au relais Flask. Ne parle jamais a SQL Server ni a l'API en direct.
     *
     *  Une erreur HTTP porte un corps `{erreur: {code, message}}` : il est lu et
     *  remonte tel quel, pour que l'utilisateur voie le motif reel (base
     *  injoignable, produit inconnu...) plutot qu'un message generique. */
    async function lireApi(chemin, parametres) {
        const requete = parametres
            ? `${chemin}?${new URLSearchParams(parametres)}`
            : chemin;

        let reponse;
        try {
            reponse = await fetch(requete, { headers: { Accept: "application/json" } });
        } catch (erreur) {
            throw new Error(`dashboard injoignable : ${erreur.message}`);
        }

        let corps = null;
        try {
            corps = await reponse.json();
        } catch (_) {
            corps = null;
        }

        if (!reponse.ok) {
            const detail = corps && corps.erreur
                ? `${corps.erreur.code} — ${corps.erreur.message}`
                : `HTTP ${reponse.status}`;
            throw new Error(detail);
        }
        return corps;
    }

    // ------------------------------------------------------- SELECTEURS

    /** Peuple le selecteur produit depuis GET /api/produits.
     *  Les 46 produits ne sont JAMAIS ecrits dans le HTML (demande §5). */
    async function chargerProduits() {
        const corps = await lireApi("/api/produits");
        produits = corps.produits || [];

        elements.produit.innerHTML = "";
        produits.forEach((produit) => {
            const option = document.createElement("option");
            option.value = String(produit.produit_id);
            // Le libelle du referentiel est affiche TEL QUEL, fautes
            // historiques comprises : le corriger romprait la correspondance
            // avec le registre de routage.
            option.textContent = produit.libelle;
            elements.produit.appendChild(option);
        });
    }

    function produitCourant() {
        const identifiant = Number(elements.produit.value);
        return produits.find((p) => p.produit_id === identifiant) || null;
    }

    /** Remplit le selecteur de plage horaire a partir des creneaux RECUS.
     *
     *  Aucun creneau n'est fabrique : on n'ecrit pas « 96 creneaux » pour un
     *  produit 15min ni « 24 » pour un produit heure. La liste est exactement
     *  celle que l'API a rendue, ce qui la rend juste pour les trois mailles. */
    function remplirPlages(series, niveau) {
        const choix = elements.plage.value;
        elements.plage.innerHTML = "";

        const auto = document.createElement("option");
        auto.value = "";
        auto.textContent = "Plage actuelle (automatique)";
        elements.plage.appendChild(auto);

        if (niveau === "jour") {
            elements.plage.disabled = true;
            return;
        }
        elements.plage.disabled = false;

        series.forEach((point) => {
            if (estAbsent(point.plage_horaire_id)) { return; }
            const debut = heureCourte(point.heure_debut);
            const fin = heureCourte(point.heure_fin);
            if (debut === null) { return; }
            const option = document.createElement("option");
            option.value = String(point.plage_horaire_id);
            option.textContent = fin === null ? debut : `${debut}-${fin}`;
            elements.plage.appendChild(option);
        });

        // Conserve la selection precedente si elle existe encore.
        if (choix && elements.plage.querySelector(`option[value="${choix}"]`)) {
            elements.plage.value = choix;
        }
    }

    // ------------------------------------------------- SELECTEUR DE PLAGE
    //
    // Maille de la grille actuellement PEUPLEE dans le selecteur. Elle sert a
    // ne reconstruire la liste que lorsque la maille change reellement : la
    // reconstruire a chaque reponse ecraserait la selection de l'utilisateur a
    // chaque rafraichissement.
    let mailleGrille = null;

    /** Remplit le selecteur de plage a partir de `donnees.grille` (P9-10).
     *
     *  La grille vient de l'API, qui la construit avec la MEME formule que le
     *  batch d'ecriture (`bornes_slot`, dont le pas est importe de
     *  `batch_agregation`). Aucune heure n'est donc calculee ici : ni
     *  « slot x 15 minutes », ni « 96 options » ecrit en dur. La cardinalite
     *  est celle du tableau recu — 96 en 15 min, 24 a l'heure, 1 au jour — et
     *  la valeur postee est le `plage_horaire_id` rendu par l'API, jamais un
     *  numero reconstitue a partir d'un libelle.
     *
     *  La liste n'est reconstruite que si la maille a change. C'est ce qui
     *  permet a une selection de survivre a un rafraichissement, tout en
     *  revenant a « Automatique » quand on passe d'un produit 15 min a un
     *  produit heure — ou le slot 61 n'existe pas et provoquerait un 400. */
    function remplirPlagesCreneau(donnees) {
        const niveau = donnees.niveau_agregation;

        // Maille `jour` : la journee EST le creneau, son slot vaut `NULL` en
        // base. Le selecteur est vide, desactive, et sa valeur remise a
        // « Automatique » pour qu'aucune plage ne parte vers l'API.
        if (niveau === "jour") {
            if (mailleGrille !== "jour") {
                elements.plage.innerHTML = "";
                const auto = document.createElement("option");
                auto.value = "";
                auto.textContent = "Plage actuelle (automatique)";
                elements.plage.appendChild(auto);
                mailleGrille = "jour";
            }
            elements.plage.value = "";
            elements.plage.disabled = true;
            return;
        }

        elements.plage.disabled = false;
        if (mailleGrille === niveau) { return; }

        // Changement de maille : la liste est refaite et la selection repart
        // d'« Automatique ». Conserver un slot d'une autre maille serait un
        // 400 garanti au prochain appel.
        elements.plage.innerHTML = "";
        const auto = document.createElement("option");
        auto.value = "";
        auto.textContent = "Plage actuelle (automatique)";
        elements.plage.appendChild(auto);

        (donnees.grille || []).forEach((creneau) => {
            if (estAbsent(creneau.plage_horaire_id)) { return; }
            const debut = heureCourte(creneau.heure_debut);
            const fin = heureCourte(creneau.heure_fin);
            if (debut === null) { return; }
            const option = document.createElement("option");
            // La VALEUR est le rang rendu par l'API. Le libelle n'est qu'un
            // affichage : il n'est jamais relu pour retrouver le rang.
            option.value = String(creneau.plage_horaire_id);
            // `heureCourte` ne garde que `HH:MM` : le dernier creneau, dont la
            // fin appartient au lendemain, s'affiche « 23:45-00:00 » et non
            // avec une date.
            option.textContent = fin === null ? debut : `${debut}-${fin}`;
            elements.plage.appendChild(option);
        });

        elements.plage.value = "";
        mailleGrille = niveau;
    }

    /** Titre central : « Plage Horaire: 15h00-15h15 » sur la capture.
     *
     *  Le creneau mis en avant est celui choisi, sinon le dernier creneau
     *  effectivement clos (donc « la plage actuelle » au sens des donnees). */
    function construireTitre(series, niveau) {
        if (niveau === "jour") {
            return "Activité journalière";
        }
        if (series.length === 0) {
            return "Plage Horaire : —";
        }

        let point = null;
        if (elements.plage.value) {
            const vise = Number(elements.plage.value);
            point = series.find((s) => s.plage_horaire_id === vise) || null;
        }
        if (point === null) {
            const clos = series.filter((s) => s.disponibilite_reel === "close");
            point = clos.length > 0 ? clos[clos.length - 1] : series[series.length - 1];
        }

        const debut = heureCourte(point.heure_debut);
        const fin = heureCourte(point.heure_fin);
        if (debut === null) { return "Plage Horaire : —"; }
        const format = (h) => h.replace(":", "h");
        return fin === null
            ? `Plage Horaire: ${format(debut)}`
            : `Plage Horaire: ${format(debut)}-${format(fin)}`;
    }

    // ------------------------------------------------------------ LEGENDE

    /** Legende maison, alignee a droite du titre comme sur la capture.
     *  Un clic bascule la visibilite de la serie correspondante. */
    function dessinerLegende() {
        elements.legende.innerHTML = "";
        if (graphique === null) { return; }

        graphique.data.datasets.forEach((jeu, index) => {
            const visible = graphique.isDatasetVisible(index);
            const entree = document.createElement("button");
            entree.type = "button";
            entree.className = "legende__entree" + (visible ? "" : " legende__entree--masquee");

            const pastille = document.createElement("span");
            pastille.className = "legende__pastille";
            pastille.style.background = jeu.borderColor;
            entree.appendChild(pastille);
            entree.appendChild(document.createTextNode(jeu.label));

            entree.addEventListener("click", () => {
                graphique.setDatasetVisibility(index, !graphique.isDatasetVisible(index));
                graphique.update();
                dessinerLegende();
            });
            elements.legende.appendChild(entree);
        });
    }

    // ---------------------------------------------------------- GRAPHIQUE

    /** Construit les trois series au format Chart.js.
     *
     *  Les valeurs sont RECOPIEES depuis le JSON, `null` compris. C'est le
     *  point ou une conversion abusive serait le plus tentante et le plus
     *  nuisible : elle ferait apparaitre une courbe a zero la ou il n'y a
     *  simplement rien a montrer. */
    function construireJeux(donnees) {
        const series = donnees.series || [];
        const niveau = donnees.produit.niveau_agregation;
        const horsPerimetre = donnees.produit.statut_perimetre === "hors_perimetre";

        // `reel` : `null` reste `null` (creneau futur ou absent).
        const reel = series.map((point) => point.reel);

        // `prediction` : `null` des que le statut n'est pas « ok ». Recopiee
        // sans clip ni arrondi.
        const prediction = series.map((point) => point.prediction);

        // `profil` : la moyenne historique. `null` si aucun profil pour ce
        // creneau — la courbe s'interrompt, elle ne retombe pas a zero.
        const profil = series.map((point) =>
            estAbsent(point.profil) ? null : point.profil.nb_transactions_moyen
        );

        const jeux = [];

        // Ordre de la capture : prediction (aire bleue), reel (points), puis
        // moyenne mobile (pointilles rouges).
        // Un produit hors perimetre n'a AUCUNE prevision : cette serie-la
        // n'est pas ajoutee du tout, plutot qu'ajoutee vide. Son PROFIL, lui,
        // est trace comme pour tout autre produit (P9-15) : depuis que le
        // perimetre des profils couvre les 46 produits du referentiel, un
        // hors-perimetre en possede un — et c'est meme le seul reperage dont
        // il dispose, puisque rien ne le predit.
        if (!horsPerimetre) {
            jeux.push({
                label: "Prédiction",
                data: prediction,
                borderColor: COULEURS.prediction,
                backgroundColor: COULEURS.predictionAire,
                borderWidth: 2,
                fill: true,
                tension: 0.4,
                pointRadius: 0,
                pointHoverRadius: 4,
                spanGaps: false,
            });
        }

        // Le reel porte des marqueurs visibles ET une aire remplie : sur la
        // capture, la courbe dominante est une aire bleue degradee ponctuee de
        // marqueurs. C'est un choix d'AFFICHAGE ; il ne change aucune valeur.
        jeux.push({
            label: "Transactions réelles",
            data: reel,
            borderColor: COULEURS.reel,
            backgroundColor: COULEURS.predictionAire,
            borderWidth: 2,
            fill: true,
            tension: 0.4,
            // A la maille `jour` il n'y a qu'UN point : sans marqueur visible,
            // il serait invisible.
            pointRadius: niveau === "jour" ? 5 : 2.5,
            pointHoverRadius: 5,
            spanGaps: false,
        });

        // Le PROFIL BATCH est trace pour TOUS les produits, hors perimetre ML
        // compris (P9-15). Aucune garde de statut ici : le profil est une
        // valeur de SECOURS, et le droit a un profil ne se confond pas avec le
        // droit a une prevision. La serie porte deja `null` la ou aucun profil
        // n'existe, et `spanGaps: false` y interrompt la courbe — un produit
        // sans profil n'a donc pas besoin d'etre exclu par un `if` : il se
        // dessine vide de lui-meme, sans jamais retomber a zero.
        jeux.push({
            // `nb_transactions_moyen`, LU dans `monitoring_profils_produits`,
            // ou il resume 8 semaines (`nb_jours_analyse`). Ce n'est PAS la
            // moyenne mobile 4 semaines de P9-11, qui vit sur l'axe des
            // observations et est recalculee a la lecture. Le libelle nomme
            // desormais ce que la courbe porte reellement.
            label: "Profil batch (8 sem)",
            data: profil,
            borderColor: COULEURS.profil,
            backgroundColor: COULEURS.profil,
            borderWidth: 2,
            borderDash: [6, 4],
            fill: false,
            tension: 0.4,
            pointRadius: niveau === "jour" ? 4 : 0,
            pointHoverRadius: 4,
            spanGaps: false,
        });

        return jeux;
    }

    function dessiner(donnees) {
        const series = donnees.series || [];
        const niveau = donnees.produit.niveau_agregation;
        const etiquettes = series.map((point) => libelleAbscisse(point, niveau));
        const jeux = construireJeux(donnees);

        if (graphique !== null) {
            graphique.destroy();
            graphique = null;
        }

        graphique = new Chart(elements.canevas.getContext("2d"), {
            type: "line",
            data: { labels: etiquettes, datasets: jeux },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: false,
                interaction: { mode: "index", intersect: false },
                plugins: {
                    // Legende native desactivee : la notre est placee a droite
                    // du titre, comme sur la capture.
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            // Une valeur absente est nommee « absent », jamais
                            // rendue comme 0.
                            label: (contexte) => {
                                const valeur = contexte.parsed.y;
                                const texte = estAbsent(valeur) ? "absent" : nombreAffiche(valeur);
                                return `${contexte.dataset.label} : ${texte}`;
                            },
                            afterBody: (elementsInfobulle) => {
                                if (elementsInfobulle.length === 0) { return ""; }
                                const point = series[elementsInfobulle[0].dataIndex];
                                if (!point) { return ""; }
                                const lignes = [];
                                if (point.disponibilite_reel === "en_cours") {
                                    lignes.push("Période en cours : réel partiel");
                                } else if (point.disponibilite_reel === "futur") {
                                    lignes.push("Période future : aucun réel");
                                }
                                // Motif d'un refus de prevision, conserve tel quel.
                                if (!estAbsent(point.statut) && point.statut !== "ok") {
                                    lignes.push(`Prévision ${point.statut}`);
                                }
                                return lignes;
                            },
                        },
                    },
                },
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: {
                            color: COULEURS.texte,
                            font: { size: 10 },
                            maxRotation: 45,
                            minRotation: 0,
                            autoSkip: true,
                            maxTicksLimit: 12,
                        },
                    },
                    y: {
                        beginAtZero: true,
                        grid: { color: COULEURS.bordure, drawBorder: false },
                        ticks: { color: COULEURS.texte, font: { size: 10 } },
                    },
                },
            },
        });

        dessinerLegende();
    }

    // ------------------------------------------------------------ RENDU

    function majInformations(donnees) {
        const produit = donnees.produit;
        const contexte = donnees.contexte;

        // Hors perimetre : mention discrete, PAS un message d'erreur. C'est un
        // etat metier normal (demande §16).
        if (produit.statut_perimetre === "hors_perimetre") {
            elements.mention.textContent =
                `Hors périmètre de prévision — réel uniquement (maille ${produit.niveau_agregation}).`;
            elements.mention.hidden = false;
        } else {
            elements.mention.textContent =
                `Maille ${produit.niveau_agregation} — stratégie ${produit.strategie_code}.`;
            elements.mention.hidden = false;
        }

        const fraicheur = contexte.fraicheur || {};
        const maj = fraicheur.reel_derniere_maj;
        const heure = estAbsent(maj) ? null : heureCourte(maj);
        elements.horodatage.innerHTML =
            `${heure === null ? "&nbsp;" : heure}<br>${contexte.date_plage}`;
    }

    /** Charge et affiche une journee pour le produit courant. */
    async function rafraichir() {
        const produit = produitCourant();
        if (produit === null || !elements.date.value) { return; }

        const jeton = ++jetonDemande;
        afficherEtat("Chargement…", `${produit.libelle} — ${elements.date.value}`, false);

        let donnees;
        try {
            donnees = await lireApi("/api/activite", {
                produit_id: produit.produit_id,
                date: elements.date.value,
            });
        } catch (erreur) {
            if (jeton !== jetonDemande) { return; }
            // Une erreur n'est jamais silencieuse : pas de graphique vide.
            afficherEtat("Erreur de lecture", erreur.message, true);
            return;
        }

        // Une reponse depassee est ignoree : elle concerne un autre produit.
        if (jeton !== jetonDemande) { return; }

        // Tri chronologique applique UNE fois, des la reception : le titre, le
        // selecteur de plage et le graphique lisent ensuite tous le meme ordre.
        donnees.series = trierParTemps(donnees.series || []);
        derniereReponse = donnees;
        const series = donnees.series;

        remplirPlages(series, donnees.produit.niveau_agregation);
        elements.titre.textContent = construireTitre(series, donnees.produit.niveau_agregation);
        majInformations(donnees);

        // `series: []` est un succes (HTTP 200) qui signifie « journee sans
        // donnee ». Il est nomme comme tel, et distingue d'une erreur.
        if (series.length === 0) {
            if (graphique !== null) { graphique.destroy(); graphique = null; }
            elements.legende.innerHTML = "";
            afficherEtat(
                "Aucune donnée pour cette journée",
                `${donnees.produit.libelle} — ${donnees.contexte.date_plage}. `
                + "La lecture a abouti : la base ne contient aucune ligne pour ce produit ce jour-là.",
                false
            );
            return;
        }

        masquerEtat();
        dessiner(donnees);
    }

    /** Re-titre sans relire l'API quand seule la plage mise en avant change. */
    function changerPlage() {
        if (derniereReponse === null) { return; }
        elements.titre.textContent = construireTitre(
            derniereReponse.series || [],
            derniereReponse.produit.niveau_agregation
        );
    }

    // ============================================================ VUE CRENEAU
    //
    // Vue metier de P9-5, etendue en P9-7 : le PROCHAIN creneau a predire,
    // replace sur l'axe de la JOURNEE.
    //
    // Le bandeau chiffre porte LE creneau cible (P9-5) :
    //
    //     prediction   l'unique prevision qui vise ce creneau, LUE en base
    //     reel         `null` tant que le creneau n'est pas clos ET traite
    //     profil       la moyenne du batch, LUE et non recalculee
    //
    // Le graphique porte la JOURNEE (P9-7), sur l'axe du temps :
    //
    //     reel courant       observe, s'arrete de lui-meme au watermark
    //     moyenne 8 semaines reference, moyenne CRENEAU PAR CRENEAU des 8
    //                        memes jours de semaine precedents
    //     prediction         UN point, sur le seul creneau cible
    //
    // Les deux « moyennes » ne sont pas la meme grandeur et ne sont pas
    // confondues : celle du bandeau vient de `monitoring_profils_produits`
    // (fenetre du batch, cle sans date), celle de la courbe est l'agregation
    // des 8 journees effectivement affichees. L'API les rend separement.
    //
    // Le creneau cible n'est PAS calcule ici : il est designe par l'API a
    // partir du watermark du batch. Le front n'a ni calendrier ni arithmetique
    // de slot a faire, et ne peut donc pas diverger du temps simule de la
    // demonstration.

    /** Etiquette d'un creneau : « 12:30 – 12:45 », ou « Journée » au jour. */
    function libelleCreneau(creneau, niveau) {
        if (niveau === "jour") { return "Journée"; }
        const debut = heureCourte(creneau.heure_debut);
        const fin = heureCourte(creneau.heure_fin);
        if (debut === null) { return "—"; }
        return fin === null ? debut : `${debut} – ${fin}`;
    }

    /** Phrase d'etat du creneau, lue des DEUX booleens que l'API distingue.
     *
     *  `statut` parle de l'horloge (futur / en cours / clos), `traite_par_batch`
     *  parle de la DONNEE. Les fusionner ferait disparaitre le cas le plus
     *  frequent de la demonstration : creneau clos mais pas encore agrege. */
    function phraseEtatCreneau(creneau) {
        if (creneau.traite_par_batch) {
            return "Créneau clôturé et traité par le batch — réel définitif.";
        }
        if (creneau.statut === "futur") {
            return "Créneau à venir — aucun réel, la prédiction est la seule valeur.";
        }
        if (creneau.statut === "en_cours") {
            // Le reel EST disponible pendant le creneau : c'est un comptage en
            // cours. Annoncer l'inverse contredirait la valeur affichee juste
            // en dessous.
            return "Créneau en cours — comptage partiel, non définitif.";
        }
        return "Créneau clôturé, pas encore traité par le batch — réel en attente.";
    }

    /** Remplit le bandeau du creneau cible : titre, etat, prediction, reel. */
    function majBandeauCreneau(donnees) {
        const creneau = donnees.creneau;
        const niveau = donnees.niveau_agregation;

        elements.creneauTitre.textContent = libelleCreneau(creneau, niveau);
        elements.creneauDate.textContent = donnees.date_plage;
        elements.creneauEtat.textContent = phraseEtatCreneau(creneau);

        // Prediction : recopiee, jamais fabriquee. Un statut de refus est
        // affiche avec son motif plutot que masque derriere un tiret muet.
        const prediction = donnees.prediction || {};
        elements.creneauPrediction.textContent = estAbsent(prediction.value)
            ? nombreAffiche(prediction.value)
            : `${nombreAffiche(prediction.value)} transactions`;
        if (!estAbsent(prediction.statut) && prediction.statut !== "ok") {
            elements.creneauPredictionNote.textContent =
                `Prévision ${prediction.statut}${prediction.message ? " — " + prediction.message : ""}`;
            elements.creneauPredictionNote.hidden = false;
        } else if (estAbsent(prediction.value)) {
            elements.creneauPredictionNote.textContent =
                "Aucune prévision enregistrée pour ce créneau.";
            elements.creneauPredictionNote.hidden = false;
        } else {
            elements.creneauPredictionNote.hidden = true;
        }

        // Reel : `null` s'affiche encore « — ». Le zero d'un creneau FUTUR,
        // lui, vient desormais de l'API comme un vrai `0` et s'affiche comme
        // tel — le front ne convertit toujours rien, il rend ce qu'il recoit.
        elements.creneauReel.textContent = nombreAffiche(donnees.reel_courant);

        // Un comptage EN COURS ne se presente pas comme une mesure finie. Le
        // drapeau vient de l'API (`reel_partiel`) et n'est pas deduit de
        // `traite_par_batch` : ce dernier est faux AUSSI quand aucune ligne
        // n'existe, cas ou il n'y a aucun comptage partiel a annoncer.
        if (donnees.reel_partiel === true) {
            elements.creneauReelLibelle.textContent = "Réel courant (partiel)";
            elements.creneauReelNote.textContent =
                "Comptage partiel — le créneau est encore en cours, la valeur "
                + "continuera d'évoluer jusqu'à sa clôture.";
        } else if (donnees.creneau && donnees.creneau.statut === "futur") {
            // Un creneau A VENIR affiche 0, mais ce zero n'est pas une mesure :
            // c'est le constat qu'aucune transaction n'a PU s'y produire, la
            // periode n'ayant pas commence. Le presenter comme une « valeur
            // definitive » le ferait passer pour une observation close, ce
            // qu'il n'est pas — il montera des que le creneau s'ouvrira.
            elements.creneauReelLibelle.textContent = "Réel du créneau (à venir)";
            elements.creneauReelNote.textContent =
                "Créneau à venir — aucune transaction observée à ce stade.";
        } else {
            elements.creneauReelLibelle.textContent = "Réel du créneau";
            elements.creneauReelNote.textContent = estAbsent(donnees.reel_courant)
                ? "« — » tant que le créneau n'est pas clôturé et traité."
                : "Créneau clôturé et traité : valeur définitive.";
        }
        elements.creneauReel.classList.toggle(
            "valeur__nombre--partiel", donnees.reel_partiel === true);

        // Profil : la moyenne LUE, avec sa profondeur.
        const profil = donnees.profil;
        if (estAbsent(profil)) {
            elements.creneauProfil.textContent = "—";
            elements.creneauProfilNote.textContent = "Aucun profil pour ce créneau.";
        } else {
            elements.creneauProfil.textContent = nombreAffiche(profil.nb_transactions_moyen);
            const jours = profil.nb_jours_analyse;
            elements.creneauProfilNote.textContent =
                estAbsent(jours) ? "" : `Moyenne sur ${jours} occurrence(s).`;
        }
    }

    /** Le graphique de la vue creneau : l'axe des OCCURRENCES du creneau.
     *
     *  L'axe porte NEUF positions, et une seule maille temporelle :
     *
     *      18/05 | 25/05 | 01/06 | 08/06 | ... | 06/07 | 13/07
     *
     *  Chaque graduation est la DATE de l'occurrence, et non son rang relatif
     *  `S-k` : le lecteur voit directement quel jour il regarde, sans avoir a
     *  recompter les semaines depuis aujourd'hui.
     *
     *  Toutes designent le MEME creneau horaire — `[08:00, 08:15[` par exemple
     *  — observe sur les huit occurrences precedentes du meme jour de semaine,
     *  puis sur le jour cible. La question posee est « ce creneau est-il
     *  habituel ? », et elle se lit sur cet axe et sur aucun autre.
     *
     *  Deux series, deux grandeurs DIFFERENTES, jamais concatenees :
     *
     *    reel        les 8 reels historiques, puis le reel du creneau courant
     *                s'il est clos et traite — `null` sinon, jamais `0`
     *    prediction  UN point, a la seule position du JOUR OBSERVE (la
     *                derniere de l'axe)
     *
     *  Le PROFIL n'est plus trace : sur un axe dont les neuf positions
     *  partagent le meme creneau, sa moyenne ne pouvait etre qu'une horizontale
     *  qui n'apprend rien de plus que le bandeau, ou elle reste affichee.
     *
     *  Rien n'est calcule ici. Les huit valeurs historiques, leurs etiquettes
     *  `JJ/MM`, leurs dates, le reel courant et la prediction viennent tous de
     *  l'API, deja replaces sur le bon creneau. Aucune des neuf dates n'est
     *  reconstruite en JS a partir d'« aujourd'hui ». Les cles `journee`, `grille` et
     *  `fenetre` restent servies par l'API mais ne sont plus consommees par
     *  cette vue. */
    /** Bande verticale marquant le CRENEAU COURANT sur le graphique.
     *
     *  Exigence §8 : « le creneau courant doit etre clairement identifiable ».
     *  Un point de plus sur une courbe ne suffit pas — il faut voir OU commence
     *  et OU finit le creneau en cours.
     *
     *  La bande est purement decorative : elle est peinte sous les courbes,
     *  a partir de l'index que l'API a designe, et ne lit AUCUNE valeur. Elle
     *  ne peut donc ni masquer une absence ni en fabriquer une.
     *
     *  La demi-largeur de part et d'autre du point vient de ce que Chart.js
     *  place un point de serie AU CENTRE de sa graduation, alors que le creneau
     *  couvre `[debut, fin[` : la bande doit donc deborder d'un demi-pas pour
     *  encadrer le creneau et non le point. */
    const bandeCreneauCourant = {
        id: "bandeCreneauCourant",
        beforeDatasetsDraw(chart, _args, options) {
            const index = options && options.index;
            if (estAbsent(index) || index < 0) { return; }
            const axeX = chart.scales.x;
            const axeY = chart.scales.y;
            if (!axeX || !axeY) { return; }

            const centre = axeX.getPixelForValue(index);
            if (!isFinite(centre)) { return; }

            // Demi-largeur de la bande. Le nombre de points est lu sur les
            // DONNEES, pas deduit des pixels : a la maille `jour` la grille n'a
            // qu'un point, et `getPixelForValue(1)` rend malgre tout une valeur
            // finie (le bord droit de l'axe). S'y fier donnerait une bande large
            // de la moitie du graphique, qui se lirait comme une plage horaire
            // au lieu d'un repere.
            const nbPoints = chart.data.labels ? chart.data.labels.length : 0;
            let demi;
            if (nbPoints > 1) {
                // Un pas de grille mesure entre deux points VOISINS reels.
                const voisin = index + 1 < nbPoints ? index + 1 : index - 1;
                demi = Math.abs(axeX.getPixelForValue(voisin) - centre) / 2;
            } else {
                // Point unique : la journee entiere EST le creneau. La bande
                // n'a donc pas de largeur propre a representer ; elle sert de
                // simple repere autour du point.
                demi = Math.min(28, (axeX.right - axeX.left) / 8);
            }
            if (!isFinite(demi) || demi <= 0) { return; }

            const ctx = chart.ctx;
            ctx.save();
            ctx.fillStyle = options.couleurFond;
            ctx.fillRect(centre - demi, axeY.top, demi * 2, axeY.bottom - axeY.top);
            ctx.strokeStyle = options.couleurBord;
            ctx.setLineDash([4, 3]);
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(centre - demi, axeY.top);
            ctx.lineTo(centre - demi, axeY.bottom);
            ctx.moveTo(centre + demi, axeY.top);
            ctx.lineTo(centre + demi, axeY.bottom);
            ctx.stroke();
            ctx.restore();
        },
    };

    function dessinerCreneau(donnees) {
        // L'axe vient de `historique` : huit entrees deja ordonnees du plus
        // ancien au plus recent par l'API, chacune portant le MEME creneau
        // horaire que la cible et SA propre date. Le front ne choisit ni les
        // dates, ni le jour de semaine, ni le rang du creneau — il les
        // affiche.
        const historique = donnees.historique || [];

        // Les huit premieres etiquettes sont celles que l'API a construites
        // (`JJ/MM`, derivees des dates qu'elle a lues) et sont recopiees telles
        // quelles. La neuvieme porte la date du JOUR OBSERVE, mise au meme
        // format depuis `date_plage` — la valeur que l'API a servie, pas une
        // date fabriquee depuis l'horloge du navigateur, qui divergerait du
        // temps simule de la demonstration. Le repli sur « Jour observe » ne
        // se declenche que si `date_plage` etait absente, ce que le contrat
        // exclut.
        const etiquettes = historique
            .map((point) => point.label)
            .concat([dateCourte(donnees.date_plage) || "Jour observé"]);

        // Recopie stricte, `null` compris. Aucun `|| 0`, aucun `??` : une
        // occurrence dont le batch n'a rien dit doit interrompre la courbe, et
        // un creneau clos non traite doit rester ABSENT — pas ramene a zero.
        // Le zero d'un creneau FUTUR arrive deja comme un `0` depuis l'API :
        // `estAbsent(0)` est faux, le point est donc trace et la courbe reste
        // continue jusqu'a lui, sans qu'aucune conversion ait lieu ici.
        const serieReel = historique
            .map((point) => point.reel)
            .concat([estAbsent(donnees.reel_courant) ? null : donnees.reel_courant]);

        // La MOYENNE MOBILE 4 SEMAINES (P9-11). Une valeur par observation,
        // RECOPIEE de `historique[]` : le front ne calcule aucune moyenne et
        // n'ouvre aucune fenetre de 4 semaines. La MM4 de chaque point vient
        // de l'API, qui seule dispose des 4 dates d'amorcage et du watermark
        // necessaire au trilemme — les recalculer ici creerait une SECONDE
        // definition de la MM4, libre de diverger de celle du projet.
        //
        // Meme parcours que `serieReel` ci-dessus, sur la MEME liste : les
        // deux series ne peuvent pas se decaler l'une par rapport a l'autre.
        // Recopie stricte, `null` compris, sans `|| 0` ni `??` : une MM4 dont
        // les quatre occurrences manquent doit interrompre la courbe, pas
        // retomber a zero.
        //
        // La 9e position est `null` : le jour observe est le point de DECISION,
        // pas une observation historique. Y tracer une MM4 melangerait une
        // reference du passe avec le creneau qu'elle sert justement a juger.
        const serieMoyenneMobile = historique
            .map((point) => point.moyenne_mobile_4s)
            .concat([null]);

        // La prediction : un seul point non nul, a la derniere position. C'est
        // la valeur LUE dans `monitoring_predictions`, telle que l'API la rend.
        const prediction = donnees.prediction || {};
        const seriePrediction = historique
            .map(() => null)
            .concat([estAbsent(prediction.value) ? null : prediction.value]);

        // La cible est, par construction de cet axe, la DERNIERE position. Elle
        // n'est plus un index a retrouver dans une grille de 96 creneaux.
        const indexCibleAxe = etiquettes.length - 1;

        const jeux = [
            {
                label: "Réel",
                data: serieReel,
                borderColor: COULEURS.reel,
                backgroundColor: COULEURS.predictionAire,
                borderWidth: 2,
                fill: true,
                tension: 0.35,
                // Les points sont VISIBLES ici : neuf occurrences se lisent
                // comme des observations distinctes, pas comme une courbe
                // continue echantillonnee.
                pointRadius: 4,
                pointHoverRadius: 6,
                // `false` comme partout : une occurrence absente laisse un
                // TROU. Enjamber ce trou tracerait un segment a travers une
                // valeur dont le batch n'a rien dit.
                spanGaps: false,
            },
            {
                // La reference METIER (D-025). Pointilles, couleur propre :
                // elle ne doit se confondre ni avec le reel, ni avec le profil
                // batch 8 semaines, qui est une AUTRE grandeur.
                label: "Moyenne mobile (4 sem)",
                data: serieMoyenneMobile,
                borderColor: COULEURS.mm4,
                backgroundColor: COULEURS.mm4,
                borderWidth: 2,
                borderDash: [6, 4],
                fill: false,
                tension: 0.35,
                pointRadius: 3,
                pointHoverRadius: 5,
                // `false` comme partout : une MM4 indefinie laisse un TROU.
                // Un `0` legitime, lui, est trace et relie normalement — c'est
                // une moyenne nulle mesuree, pas une absence.
                spanGaps: false,
            },
            {
                // `showLine: false` interdit a Chart.js de relier ce point a
                // quoi que ce soit : la prediction ne se raccorde pas au reel,
                // ce sont deux grandeurs distinctes.
                label: "Prédiction",
                data: seriePrediction,
                borderColor: COULEURS.prediction,
                backgroundColor: COULEURS.prediction,
                borderWidth: 0,
                showLine: false,
                fill: false,
                pointRadius: 7,
                pointStyle: "rectRot",
                pointHoverRadius: 9,
                spanGaps: false,
            },
        ];

        if (graphique !== null) {
            graphique.destroy();
            graphique = null;
        }

        graphique = new Chart(elements.canevas.getContext("2d"), {
            type: "line",
            data: { labels: etiquettes, datasets: jeux },
            plugins: [bandeCreneauCourant],
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: false,
                interaction: { mode: "index", intersect: false },
                plugins: {
                    legend: { display: false },
                    bandeCreneauCourant: {
                        index: indexCibleAxe,
                        couleurFond: COULEURS.bandeCreneau,
                        couleurBord: COULEURS.prediction,
                    },
                    tooltip: {
                        callbacks: {
                            label: (contexte) => {
                                const valeur = contexte.parsed.y;
                                const texte = estAbsent(valeur)
                                    ? "absent"
                                    : nombreAffiche(valeur);
                                return `${contexte.dataset.label} : ${texte}`;
                            },
                            afterBody: (infos) => {
                                if (infos.length === 0) { return ""; }
                                const index = infos[0].dataIndex;
                                // Chaque position porte SA date : celle de
                                // l'occurrence historique, ou celle du jour
                                // cible pour la derniere. Les afficher toutes
                                // sous `date_plage` daterait les huit
                                // historiques du jour observe.
                                if (index === indexCibleAxe) {
                                    return [
                                        donnees.date_plage,
                                        "Créneau cible",
                                        phraseEtatCreneau(donnees.creneau),
                                    ];
                                }
                                const point = historique[index];
                                return point ? [point.date] : "";
                            },
                        },
                    },
                },
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: {
                            color: COULEURS.texte,
                            font: { size: 11 },
                            // Neuf etiquettes tiennent toutes : `autoSkip`
                            // reste desactive pour qu'aucune occurrence ne
                            // disparaisse de l'axe.
                            autoSkip: false,
                        },
                    },
                    y: {
                        beginAtZero: true,
                        grid: { color: COULEURS.bordure, drawBorder: false },
                        ticks: { color: COULEURS.texte, font: { size: 10 } },
                    },
                },
            },
        });

        dessinerLegende();
    }

    /** Charge et affiche le creneau courant du produit selectionne.
     *
     *  Deux dimensions, toutes deux facultatives et independantes :
     *
     *    date   envoyee seulement si « Forcer cette date » est cochee ; sinon
     *           c'est le WATERMARK qui choisit le jour, cote API.
     *    plage  envoyee seulement si une plage precise est selectionnee ;
     *           « Automatique » (valeur vide) n'envoie RIEN, ce qui laisse
     *           l'API sur son comportement d'origine.
     *
     *  Le slot automatique n'est jamais recalcule ici : ne pas envoyer le
     *  parametre est precisement la facon de le demander. Le reproduire en JS
     *  ferait diverger le dashboard du temps simule de la demonstration. */
    async function rafraichirCreneau() {
        const produit = produitCourant();
        if (produit === null) { return; }

        const jeton = ++jetonDemande;
        afficherEtat("Chargement…", produit.libelle, false);

        const parametres = { produit_id: produit.produit_id };
        if (elements.date.value && elements.dateActive.checked) {
            parametres.date = elements.date.value;
        }
        // `""` = « Automatique » : le parametre est ABSENT de la requete, il
        // n'est pas envoye vide. Le selecteur desactive (maille `jour`) porte
        // toujours `""`, donc aucune plage ne part pour une prediction JOUR.
        if (elements.plage.value !== "" && !elements.plage.disabled) {
            parametres.plage_horaire_id = elements.plage.value;
        }

        let donnees;
        try {
            donnees = await lireApi("/api/creneau", parametres);
        } catch (erreur) {
            if (jeton !== jetonDemande) { return; }
            afficherEtat("Erreur de lecture", erreur.message, true);
            return;
        }
        if (jeton !== jetonDemande) { return; }

        derniereReponse = donnees;
        // Le selecteur est peuple depuis la GRILLE rendue par l'API, et
        // seulement quand la maille change : une selection en cours survit
        // ainsi a un rafraichissement, mais un changement de maille la remet a
        // « Automatique » plutot que de poster un slot inexistant.
        remplirPlagesCreneau(donnees);
        majBandeauCreneau(donnees);
        majInformationsCreneau(donnees);
        // Titre central, comme sur l'image de reference : « Plage Horaire:
        // 08h00-08h15 ». Les bornes viennent de l'API, jamais du slot nu.
        const c = donnees.creneau || {};
        const d = heureCourte(c.heure_debut);
        const f = heureCourte(c.heure_fin);
        elements.titre.textContent =
            donnees.niveau_agregation === "jour" || d === null
                ? "Activité journalière"
                : `Plage Horaire: ${d.replace(":", "h")}-${(f || "").replace(":", "h")}`;
        masquerEtat();
        dessinerCreneau(donnees);
    }

    /** Pied de page de la vue creneau : perimetre et etat du batch. */
    function majInformationsCreneau(donnees) {
        const produit = donnees.produit;
        if (produit.statut_perimetre === "hors_perimetre") {
            elements.mention.textContent =
                `Hors périmètre de prévision — réel uniquement (maille ${produit.niveau_agregation}).`;
        } else {
            elements.mention.textContent =
                `Maille ${produit.niveau_agregation} — stratégie ${produit.strategie_code}.`;
        }
        elements.mention.hidden = false;

        // Le watermark est affiche TEL QUEL : c'est le temps de reference de la
        // demonstration, et le lecteur doit pouvoir verifier que le dashboard
        // suit bien le scenario et non l'horloge de la machine.
        const batch = donnees.batch || {};
        elements.horodatage.innerHTML =
            `flux ${batch.flux || "—"}<br>watermark ${batch.watermark || "—"}`;
    }

    // ------------------------------------------------------------ DEMARRAGE

    async function demarrer() {
        const aujourdhui = new Date();
        elements.enteteDate.textContent = dateEnToutesLettres(aujourdhui);

        // `?produit_id=..&date=..` : rend une vue directement adressable
        // (partage d'un lien, verification visuelle reproductible). Ce sont les
        // MEMES parametres que ceux du selecteur, pas un second chemin de
        // donnees : ils ne font que preselectionner les controles.
        const parametresUrl = new URLSearchParams(window.location.search);

        // Date par defaut : celle du jour. L'utilisateur la change librement ;
        // aucune date n'est devinee a partir du contenu de la base.
        elements.date.value = parametresUrl.get("date") || dateLocaleIso(aujourdhui);

        // Vue par defaut : le prochain creneau (P9-5). `rafraichir` — la vue
        // journee de P9-3 — reste en place et joignable, mais n'est plus le
        // point d'entree : la demande §1 impose que la vue principale soit
        // centree sur le creneau.
        elements.produit.addEventListener("change", rafraichirCreneau);
        elements.date.addEventListener("change", rafraichirCreneau);
        if (elements.dateActive !== null) {
            elements.dateActive.addEventListener("change", rafraichirCreneau);
        }
        // Changer de plage RELIT l'API : les neuf points, le profil et la
        // prevision changent tous de creneau. Retitrer sans relire (ce que
        // faisait `changerPlage`) laisserait a l'ecran les donnees de l'ancien
        // creneau sous un nouveau titre.
        elements.plage.addEventListener("change", rafraichirCreneau);
        elements.rafraichir.addEventListener("click", rafraichirCreneau);

        try {
            await chargerProduits();
        } catch (erreur) {
            afficherEtat("Référentiel produits indisponible", erreur.message, true);
            return;
        }

        const produitDemande = parametresUrl.get("produit_id");
        if (produitDemande
            && elements.produit.querySelector(`option[value="${produitDemande}"]`)) {
            elements.produit.value = produitDemande;
        }

        await rafraichirCreneau();
    }

    document.addEventListener("DOMContentLoaded", demarrer);
})();
