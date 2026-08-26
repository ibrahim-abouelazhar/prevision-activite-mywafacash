/* ===========================================================================
 * 06_create_monitoring_profils_produits.sql
 * ---------------------------------------------------------------------------
 * Table CIBLE du calculateur de profils (etape P8-6).
 *
 *     dbo.monitoring_activite_produits
 *              |
 *              +--> REEL          (lu directement par le dashboard)
 *              |
 *              +--> src/data/profils_produits.py  (calcul Python)
 *                        |
 *                        v
 *              dbo.monitoring_profils_produits    (PROFIL historique)
 *
 * Elle porte le COMPORTEMENT HABITUEL observe : « pour ce produit, ce jour de
 * semaine et cette plage horaire, a quoi ressemble d'ordinaire l'activite ? ».
 *
 * Ce n'est NI une feature ML, NI une prevision :
 *   - aucune de ces colonnes n'entre dans LightGBM ;
 *   - la prevision vit dans dbo.monitoring_predictions et nulle part ailleurs ;
 *   - le profil est un simple resume statistique du passe OBSERVE.
 *
 * Le dashboard superpose les trois sources sur la meme cle temporelle :
 *
 *     reel      <- monitoring_activite_produits (date_plage, plage_horaire_id)
 *     prevision <- monitoring_predictions       (date_plage, plage_horaire_id)
 *     profil    <- CETTE TABLE                  (jour_semaine, plage_horaire_id)
 *
 * La difference est essentielle : le reel et la prevision sont DATES, le
 * PROFIL ne l'est pas. Il est indexe par jour de semaine, pas par jour
 * calendaire : c'est ce qui en fait une reference reutilisable d'une semaine
 * sur l'autre. La fenetre d'observation qui l'a produit est tracee par
 * `nb_jours_analyse` et par le rapport de calcul, pas par une date de ligne.
 *
 * MAILLE : portee par `niveau_agregation`, dictee par le registre de routage
 * (config/routage_produits.yaml), jamais devinee ici. Convention IDENTIQUE a
 * celle des tables 03 et 05, 1-indexee (P8-1B section 3) :
 *   '15min' -> plage_horaire_id dans [1, 96]
 *   'heure' -> plage_horaire_id dans [1, 24]
 *   'jour'  -> plage_horaire_id NULL
 *
 * Les 25 produits HORS PERIMETRE ne recoivent AUCUNE ligne ici. Leur activite
 * reste stockee dans monitoring_activite_produits a la maille 'jour' (c'est une
 * convention de stockage), mais leur fabriquer un profil destine au forecasting
 * leur donnerait une reference qu'ils n'ont pas. L'absence EST le resultat.
 * =========================================================================== */

SET ANSI_NULLS ON;
SET QUOTED_IDENTIFIER ON;
GO

IF OBJECT_ID('dbo.monitoring_profils_produits', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.monitoring_profils_produits
    (
        /* --- Identifiant TECHNIQUE ---------------------------------------- */
        -- Confort de jointure et de journalisation UNIQUEMENT. Ce n'est PAS la
        -- cle metier : celle-ci est portee par UX_profils_cle ci-dessous. Un
        -- recalcul complet peut renumeroter les profils sans que cela change
        -- quoi que ce soit au sens de la table.
        profil_id            bigint          IDENTITY(1, 1) NOT NULL,

        /* --- Cle metier du profil ----------------------------------------- */

        -- Maille. Ce n'est PAS un statut : 'hors_perimetre' n'a rien a faire
        -- ici, il appartient au registre de routage.
        niveau_agregation    varchar(10)     NOT NULL,

        -- Identifiant projet du produit (1..46), defini par
        -- data/referentiel/produits.csv. Jamais deduit d'un ordre SQL, d'un
        -- ROW_NUMBER ou d'une correspondance statistique.
        produit_id           smallint        NOT NULL,

        -- Convention pandas / projet : 0 = lundi ... 6 = dimanche. C'est la
        -- convention de `dt.dayofweek` utilisee par src/features/
        -- temporal_features.py et par tout l'EDA. Elle n'est PAS redefinie ici.
        jour_semaine         tinyint         NOT NULL,

        -- Rang 1-indexe du creneau DANS la journee. NULL a la maille 'jour'.
        plage_horaire_id     smallint        NULL,

        -- Type de jour. Ensemble FERME, derive du referentiel calendaire
        -- existant (data/calendar/*.csv) et d'aucune autre source :
        --   'FERIE'  <=> la date porte un evenement de type 'ferie_chome',
        --                definition strictement identique a `est_ferie` de
        --                src/features/calendar_features.py ;
        --   'NORMAL' <=> tout le reste.
        -- Aucune categorie supplementaire (WEEKEND, RAMADAN, ...) n'est
        -- introduite : ce serait une SECONDE definition du type de jour, et le
        -- week-end est deja porte sans perte par `jour_semaine`.
        type_jour            varchar(16)     NOT NULL,

        /* --- Dimensions metier HORS PERIMETRE du projet -------------------- */
        -- Presentes pour rester fidele au schema de l'encadrant, laissees a
        -- NULL : le moteur est entraine sur un panel national tous canaux
        -- confondus. Inventer une valeur ici fabriquerait de la donnee, et
        -- fabriquerait surtout une dimension d'analyse qui n'existe pas.
        -- Elles n'entrent dans AUCUN groupby du calculateur.
        pay_id               int             NULL,
        region_id            int             NULL,
        ville_id             int             NULL,
        secteur_id           int             NULL,

        /* --- Resume statistique de l'activite observee --------------------- */
        -- Tous calcules sur les observations REELLEMENT PRESENTES dans
        -- monitoring_activite_produits sur la fenetre retenue. Aucun creneau
        -- absent n'est comble par un zero : un zero present est un VRAI zero
        -- (absence d'activite mesuree), un creneau absent est un INCONNU, et
        -- les confondre ecraserait la moyenne vers le bas.
        nb_transactions_moyen   float        NOT NULL,
        nb_transactions_median  float        NOT NULL,

        -- Ecart-type d'ECHANTILLON (ddof = 1), coherent avec pandas `.std()`.
        -- NULL quand nb_jours_analyse = 1 : l'ecart-type d'une observation
        -- unique n'est pas zero, il est INDEFINI. Ecrire 0 laisserait croire a
        -- une regularite parfaite la ou il n'y a qu'un seul point.
        ecart_type              float        NULL,

        nb_transactions_min     int          NOT NULL,
        nb_transactions_max     int          NOT NULL,

        -- Nombre d'observations reellement agregees pour cette cle. A la maille
        -- 15min/heure, c'est le nombre de JOURS distincts ayant fourni ce
        -- creneau ; a la maille jour, le nombre de jours tout court. Il donne
        -- au dashboard de quoi juger si le profil est fiable ou anecdotique.
        nb_jours_analyse        int          NOT NULL,

        /* --- Seuils d'alerte : HORS PERIMETRE P8-6 ------------------------- */
        -- Les colonnes existent pour rester compatibles avec le systeme de
        -- l'encadrant, mais AUCUNE formule jaune/orange/rouge n'est decidee a
        -- cette etape. Elles restent NULL. Inventer un seuil, ce serait
        -- inventer une politique d'alerte metier qui n'a pas ete arbitree.
        seuil_jaune             float        NULL,
        seuil_orange            float        NULL,
        seuil_rouge             float        NULL,

        /* --- Metadonnees d'alimentation (jamais des features) -------------- */

        -- Posee a l'INSERT, JAMAIS reecrite.
        date_creation           datetime2(3) NOT NULL,

        -- Reecrite a chaque UPDATE qui change EFFECTIVEMENT une statistique.
        -- SQL Server ne la met PAS a jour tout seul : c'est le MERGE de
        -- src/data/profils_produits.py qui la pose, exactement comme pour les
        -- tables 03 et 05. Un recalcul a l'identique ne la touche pas.
        date_derniere_maj       datetime2(3) NOT NULL,

        CONSTRAINT PK_monitoring_profils PRIMARY KEY NONCLUSTERED (profil_id),

        CONSTRAINT CK_profils_niveau
            CHECK (niveau_agregation IN ('15min', 'heure', 'jour')),

        -- Ensemble ferme, refuse au plus pres de la donnee et pas seulement
        -- dans le code Python.
        CONSTRAINT CK_profils_type_jour
            CHECK (type_jour IN ('NORMAL', 'FERIE')),

        -- 0 = lundi ... 6 = dimanche.
        CONSTRAINT CK_profils_jour_semaine
            CHECK (jour_semaine BETWEEN 0 AND 6),

        -- La forme de la ligne doit correspondre a sa maille : c'est cette
        -- contrainte qui interdit STRUCTURELLEMENT d'eclater un produit 'jour'
        -- en 96 creneaux, ou de servir un slot 1..96 a la maille heure.
        CONSTRAINT CK_profils_forme_maille CHECK
        (
            (niveau_agregation = 'jour'  AND plage_horaire_id IS NULL)
         OR (niveau_agregation = 'heure' AND plage_horaire_id BETWEEN 1 AND 24)
         OR (niveau_agregation = '15min' AND plage_horaire_id BETWEEN 1 AND 96)
        ),

        -- Un comptage n'est jamais negatif, et les statistiques d'un comptage
        -- non plus.
        CONSTRAINT CK_profils_valeurs_positives CHECK
        (
            nb_transactions_moyen  >= 0
        AND nb_transactions_median >= 0
        AND nb_transactions_min    >= 0
        AND nb_transactions_max    >= 0
        AND (ecart_type IS NULL OR ecart_type >= 0)
        ),

        -- Coherence interne du resume : l'ordre min <= moyenne <= max et
        -- min <= mediane <= max doit tenir, sinon le resume est faux.
        CONSTRAINT CK_profils_bornes CHECK
        (
            nb_transactions_min <= nb_transactions_max
        AND nb_transactions_moyen  BETWEEN nb_transactions_min AND nb_transactions_max
        AND nb_transactions_median BETWEEN nb_transactions_min AND nb_transactions_max
        ),

        -- Un profil sans observation n'est pas un profil.
        CONSTRAINT CK_profils_nb_jours
            CHECK (nb_jours_analyse >= 1),

        -- L'ecart-type est INDEFINI a une seule observation, et DEFINI au-dela.
        -- La contrainte rend impossible d'ecrire 0 la ou il n'y a qu'un point.
        CONSTRAINT CK_profils_ecart_type_defini CHECK
        (
            (nb_jours_analyse = 1 AND ecart_type IS NULL)
         OR (nb_jours_analyse > 1 AND ecart_type IS NOT NULL)
        )
    );

    /* --- CLE METIER / IDEMPOTENCE ------------------------------------------
     * Un profil est unique pour (maille, produit, jour de semaine, creneau,
     * type de jour). C'est SQL qui le garantit, pas seulement Python : deux
     * recalculs concurrents ne peuvent pas dupliquer un profil.
     *
     * `plage_horaire_id` est NULLABLE : un index UNIQUE de SQL Server traite
     * tous les NULL comme egaux entre eux, ce qui est exactement voulu ici
     * (une seule ligne par produit / jour de semaine / type de jour a la maille
     * 'jour'). Meme raisonnement et meme comportement qu'en 03.
     *
     * L'ordre des colonnes calque UX_monitoring_agregat et UX_predictions_maille
     * autant que la nature du profil le permet (il n'a pas de `date_plage`).
     * -------------------------------------------------------------------- */
    CREATE UNIQUE CLUSTERED INDEX UX_profils_cle
        ON dbo.monitoring_profils_produits
           (niveau_agregation, produit_id, jour_semaine, plage_horaire_id, type_jour);

    -- Support du dashboard : « tout le profil d'un produit », c'est-a-dire la
    -- courbe de reference d'une journee type, en une seule lecture.
    CREATE NONCLUSTERED INDEX IX_profils_produit
        ON dbo.monitoring_profils_produits (produit_id, niveau_agregation)
        INCLUDE (jour_semaine, plage_horaire_id, type_jour,
                 nb_transactions_moyen, nb_transactions_median, ecart_type,
                 nb_transactions_min, nb_transactions_max, nb_jours_analyse);
END;
GO
