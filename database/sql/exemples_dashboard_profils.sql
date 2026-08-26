/* ===========================================================================
 * exemples_dashboard_profils.sql  (etape P8-6, section 19)
 * ---------------------------------------------------------------------------
 * Requetes de VERIFICATION, pas un dashboard. Elles demontrent que les trois
 * tables portent deja tout ce qu'il faut a la future courbe, et que le
 * frontend n'aura donc AUCUNE statistique a recalculer :
 *
 *     monitoring_activite_produits  -> REEL
 *     monitoring_predictions        -> PREVISION
 *     monitoring_profils_produits   -> PROFIL (reference historique)
 *
 * Le dashboard n'est PAS construit a cette etape. Ces requetes ne sont
 * appelees par aucun code de production.
 *
 * ATTENTION a la nature des trois sources : le REEL et la PREVISION sont
 * DATES, le PROFIL ne l'est pas. Il se joint donc sur le jour de SEMAINE et le
 * type de jour, jamais sur `date_plage` — c'est exactement ce qui en fait une
 * reference reutilisable d'une semaine sur l'autre.
 * =========================================================================== */


/* ---------------------------------------------------------------------------
 * 1. La courbe de reference d'un produit : « une journee type »
 *
 * C'est la requete que le dashboard posera pour tracer le profil historique,
 * exactement les colonnes demandees en section 19.
 * ------------------------------------------------------------------------ */

SELECT  r.produit                                AS produit,
        p.jour_semaine                           AS jour_semaine,  -- 0 = lundi
        p.plage_horaire_id                       AS plage_horaire,
        p.type_jour,
        p.nb_transactions_moyen,
        p.nb_transactions_median,
        p.ecart_type,
        p.nb_transactions_min                    AS [min],
        p.nb_transactions_max                    AS [max],
        p.nb_jours_analyse
FROM        dbo.monitoring_profils_produits AS p
CROSS APPLY (SELECT CAST(p.produit_id AS varchar(4)) AS produit) AS r
WHERE   p.produit_id        = 10
  AND   p.niveau_agregation = '15min'
  AND   p.jour_semaine      = 0          -- lundi
  AND   p.type_jour         = 'NORMAL'
ORDER BY p.plage_horaire_id;
GO


/* ---------------------------------------------------------------------------
 * 2. REEL + PREVISION + PROFIL cote a cote, pour une journee donnee
 *
 * La superposition complete du dashboard cible. Les trois sources restent des
 * LECTURES : aucune moyenne, aucune mediane, aucun ecart-type n'est calcule
 * ici. Tout le travail statistique a deja ete fait en Python par
 * src/data/profils_produits.py.
 *
 * Les jointures sont des LEFT JOIN a partir du reel : un creneau sans
 * prevision (produit non servi, refus du moteur) ou sans profil (creneau
 * jamais observe sur la fenetre) doit apparaitre avec un trou, pas disparaitre
 * de la courbe et pas davantage etre comble par un zero.
 *
 * DATEPART(weekday) depend de @@DATEFIRST et compte a partir du DIMANCHE : il
 * ne donne PAS la convention du projet (0 = lundi, `dt.dayofweek` de pandas).
 * La conversion ci-dessous est independante de la configuration du serveur.
 * ------------------------------------------------------------------------ */

DECLARE @jour date = '2026-04-27';   -- un lundi

WITH reel AS (
    SELECT  a.produit_id,
            a.niveau_agregation,
            a.date_plage,
            a.plage_horaire_id,
            a.heure_debut,
            a.heure_fin,
            a.nb_transactions,
            -- 0 = lundi ... 6 = dimanche, quel que soit @@DATEFIRST.
            CAST((DATEDIFF(day, '1900-01-01', a.date_plage) % 7) AS tinyint)
                AS jour_semaine
    FROM    dbo.monitoring_activite_produits AS a
    WHERE   a.date_plage        = @jour
      AND   a.produit_id        = 10
      AND   a.niveau_agregation = '15min'
)
SELECT  reel.date_plage,
        reel.plage_horaire_id,
        reel.heure_debut,
        reel.heure_fin,

        reel.nb_transactions              AS reel,

        prev.prediction                   AS prevision,
        prev.statut                       AS statut_prevision,

        prof.nb_transactions_moyen        AS profil_moyen,
        prof.nb_transactions_median       AS profil_median,
        prof.ecart_type                   AS profil_ecart_type,
        prof.nb_transactions_min          AS profil_min,
        prof.nb_transactions_max          AS profil_max,
        prof.nb_jours_analyse             AS profil_nb_jours
FROM        reel
-- PREVISION : meme cle temporelle que le reel, calque exact.
LEFT JOIN   dbo.monitoring_predictions AS prev
       ON   prev.niveau_agregation = reel.niveau_agregation
      AND   prev.produit_id        = reel.produit_id
      AND   prev.date_plage        = reel.date_plage
      AND   prev.plage_horaire_id  = reel.plage_horaire_id
-- PROFIL : PAS de `date_plage`. On joint sur le jour de SEMAINE et le type de
-- jour, qui sont ce que le profil resume.
LEFT JOIN   dbo.monitoring_profils_produits AS prof
       ON   prof.niveau_agregation = reel.niveau_agregation
      AND   prof.produit_id        = reel.produit_id
      AND   prof.jour_semaine      = reel.jour_semaine
      AND   prof.plage_horaire_id  = reel.plage_horaire_id
      AND   prof.type_jour         = 'NORMAL'
ORDER BY    reel.plage_horaire_id;
GO


/* ---------------------------------------------------------------------------
 * 3. Couverture : quels produits ont un profil, et a quelle maille
 *
 * Controle de perimetre. Attendu : 21 produits (13 en '15min', 5 en 'heure',
 * 3 en 'jour'), et AUCUN des 25 produits hors perimetre.
 * ------------------------------------------------------------------------ */

SELECT  niveau_agregation,
        COUNT(DISTINCT produit_id)  AS produits,
        COUNT(*)                    AS profils,
        MIN(plage_horaire_id)       AS slot_min,
        MAX(plage_horaire_id)       AS slot_max,
        MIN(nb_jours_analyse)       AS jours_min,
        MAX(nb_jours_analyse)       AS jours_max
FROM    dbo.monitoring_profils_produits
GROUP BY niveau_agregation
ORDER BY niveau_agregation;
GO


/* ---------------------------------------------------------------------------
 * 4. Profil journalier des 3 produits de Classe 2
 *
 * Verifie qu'ils sont bien la, a `plage_horaire_id` NULL, et qu'ils n'ont pas
 * ete eclates en 96 creneaux.
 * ------------------------------------------------------------------------ */

SELECT  produit_id,
        jour_semaine,
        type_jour,
        plage_horaire_id,          -- doit etre NULL sur toutes les lignes
        nb_transactions_moyen,
        nb_transactions_median,
        ecart_type,
        nb_transactions_min,
        nb_transactions_max,
        nb_jours_analyse
FROM    dbo.monitoring_profils_produits
WHERE   niveau_agregation = 'jour'
ORDER BY produit_id, jour_semaine, type_jour;
GO
