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
        texte: couleur("--text-muted") || "#8b91a1",
        bordure: couleur("--border-color") || "#e3e6ec",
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
     *  est une decision d'ecran et ne modifie aucune donnee stockee. */
    function nombreAffiche(valeur) {
        if (estAbsent(valeur)) { return "—"; }
        return Number(valeur).toLocaleString("fr-FR", { maximumFractionDigits: 2 });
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
        // Un produit hors perimetre n'a NI prevision NI profil : ces series ne
        // sont pas ajoutees du tout, plutot qu'ajoutees vides.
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

        if (!horsPerimetre) {
            jeux.push({
                label: "Moyenne mobile (profil)",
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
        }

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
    // Vue metier de P9-5 : le PROCHAIN creneau a predire, replace dans son
    // historique. Elle remplace la journee de 96 points comme vue principale.
    //
    //     S-8 .. S-1   les 8 memes creneaux des 8 semaines precedentes (reel)
    //     profil       la moyenne historique, en ligne de reference
    //     aujourd'hui  la prediction, puis le reel des que le creneau est clos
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
            return "Créneau en cours — réel non disponible tant qu'il n'est pas clôturé.";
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
        elements.creneauPrediction.textContent = nombreAffiche(prediction.value);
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

        // Reel : `null` s'affiche « — », JAMAIS 0. C'est toute la regle P9-3c
        // rendue visible a l'ecran.
        elements.creneauReel.textContent = nombreAffiche(donnees.reel_courant);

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

    /** Le graphique de la vue creneau : S-8..S-1, puis le point du jour.
     *
     *  Deux series distinctes sur le MEME axe, et non une seule concatenee :
     *  l'historique et le jour courant ne sont pas la meme grandeur (l'un est
     *  observe et definitif, l'autre est en train de se faire). Les melanger
     *  dans une courbe unique laisserait croire a une continuite qui n'existe
     *  pas. Le profil traverse le graphique en ligne de reference. */
    function dessinerCreneau(donnees) {
        const historique = donnees.historique || [];
        const etiquettes = historique.map((point) => point.label);
        etiquettes.push("Aujourd'hui");

        // Historique : les valeurs telles quelles, `null` compris (un creneau
        // historique non traite reste absent, il ne devient pas zero).
        const serieHistorique = historique.map((point) => point.reel);
        serieHistorique.push(null); // rien de l'historique sur la colonne du jour

        // Le jour courant : deux points sur la DERNIERE colonne uniquement.
        const vides = historique.map(() => null);
        const seriePrediction = vides.concat([
            donnees.prediction ? donnees.prediction.value : null,
        ]);
        const serieReel = vides.concat([donnees.reel_courant]);

        // Profil : ligne horizontale de reference sur toute la largeur. Ce
        // n'est pas une valeur par colonne, c'est LA moyenne du creneau ; elle
        // est donc repetee, et non recalculee point par point.
        const moyenne = estAbsent(donnees.profil)
            ? null
            : donnees.profil.nb_transactions_moyen;
        const serieProfil = etiquettes.map(() => moyenne);

        const jeux = [
            {
                label: "Réel des 8 semaines",
                data: serieHistorique,
                borderColor: COULEURS.reel,
                backgroundColor: COULEURS.predictionAire,
                borderWidth: 2,
                fill: true,
                tension: 0.35,
                pointRadius: 4,
                pointHoverRadius: 6,
                spanGaps: false,
            },
            {
                label: "Profil (moyenne)",
                data: serieProfil,
                borderColor: COULEURS.profil,
                backgroundColor: COULEURS.profil,
                borderWidth: 2,
                borderDash: [6, 4],
                fill: false,
                tension: 0,
                pointRadius: 0,
                pointHoverRadius: 0,
                // `spanGaps` reste a `false` comme partout ailleurs : la
                // moyenne est repetee sur chaque colonne, donc cette serie
                // n'a aucun trou a enjamber. Autoriser l'enjambement ici
                // ouvrirait une exception a la regle sans en avoir besoin.
                spanGaps: false,
            },
            {
                label: "Prédiction",
                data: seriePrediction,
                borderColor: COULEURS.prediction,
                backgroundColor: COULEURS.prediction,
                borderWidth: 0,
                fill: false,
                pointRadius: 7,
                pointStyle: "rectRot",
                pointHoverRadius: 9,
                spanGaps: false,
            },
            {
                label: "Réel du créneau",
                data: serieReel,
                borderColor: COULEURS.reel,
                backgroundColor: COULEURS.reel,
                borderWidth: 0,
                fill: false,
                pointRadius: 7,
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
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: false,
                interaction: { mode: "index", intersect: false },
                plugins: {
                    legend: { display: false },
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
                                const point = historique[index];
                                if (!point) {
                                    // Derniere colonne : le creneau du jour.
                                    return [donnees.date_plage,
                                            phraseEtatCreneau(donnees.creneau)];
                                }
                                const lignes = [point.date];
                                if (!point.traite_par_batch) {
                                    lignes.push("Créneau non traité par le batch");
                                }
                                return lignes;
                            },
                        },
                    },
                },
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: { color: COULEURS.texte, font: { size: 11 } },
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

    /** Charge et affiche le prochain creneau du produit courant.
     *
     *  Aucune date n'est envoyee par defaut : c'est le WATERMARK qui choisit le
     *  jour, cote API. Le champ « date de reference » ne sert qu'a observer un
     *  autre jour au meme rang de creneau. */
    async function rafraichirCreneau() {
        const produit = produitCourant();
        if (produit === null) { return; }

        const jeton = ++jetonDemande;
        afficherEtat("Chargement…", produit.libelle, false);

        const parametres = { produit_id: produit.produit_id };
        if (elements.date.value && elements.dateActive.checked) {
            parametres.date = elements.date.value;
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
        majBandeauCreneau(donnees);
        majInformationsCreneau(donnees);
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
        elements.plage.addEventListener("change", changerPlage);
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
