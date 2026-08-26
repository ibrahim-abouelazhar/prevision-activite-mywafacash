/* ===========================================================================
 * 05_create_monitoring_predictions.sql
 * ---------------------------------------------------------------------------
 * Table CIBLE de l'ecrivain de previsions (etape P8-4).
 *
 *     Ordonnanceur --> Predicteur --> ResultatPrevision
 *                                            |
 *                                            v
 *                             src/data/ecrivain_predictions.py
 *                                            |
 *                                            v
 *                             dbo.monitoring_predictions
 *
 * Elle porte la PREVISION ML. Elle ne porte AUCUNE feature (`lag_1`, `lag_96`,
 * `rolling_mean96`, `ect_4`, ...) : celles-ci sont calculees en Python au
 * moment du scoring et ne sont jamais persistees. Elle ne porte pas non plus
 * les colonnes metier non utilisees par le ML (`pay_id`, `region_id`,
 * `ville_id`, `secteur_id`, `montant_total`).
 *
 * Le REEL vit dans dbo.monitoring_activite_produits ; le PROFIL historique
 * dans monitoring_profils_produits (hors perimetre P8-4). La structure
 * temporelle est ici volontairement le CALQUE de celle du reel, afin que le
 * dashboard joigne les deux sur :
 *
 *     (produit_id, niveau_agregation, date_plage, plage_horaire_id)
 *
 * MAILLE : portee par `niveau_agregation`, dictee par le registre de routage.
 *   '15min' -> plage_horaire_id dans [1, 96]   (1 -> 00:00-00:15)
 *   'heure' -> plage_horaire_id dans [1, 24]   (1 -> 00:00-01:00)
 *   'jour'  -> plage_horaire_id / heure_debut / heure_fin NULL
 *
 * La maille 'jour' porte les trois regles gelees de Classe 2 (`mm7`, `mm56`,
 * `regle_paie`). Son grain est (produit, date) : une prevision journaliere
 * n'est PAS un creneau, et aucun slot 1..96 n'est fabrique pour elle. La forme
 * est le CALQUE exact de celle du reel (03_create_monitoring_activite_produits),
 * pour que la jointure reel <-> prevision reste un balayage aligne y compris
 * au jour. Aucune valeur `hors_perimetre` n'est admise dans
 * `niveau_agregation` -- c'est un STATUT, pas une maille.
 * =========================================================================== */

SET ANSI_NULLS ON;
SET QUOTED_IDENTIFIER ON;
GO

IF OBJECT_ID('dbo.monitoring_predictions', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.monitoring_predictions
    (
        /* --- Identifiant technique ---------------------------------------- */
        -- Confort de jointure et de journalisation UNIQUEMENT. Ce n'est PAS la
        -- cle metier : celle-ci est portee par UX_predictions_maille ci-dessous.
        prediction_id        bigint          IDENTITY(1, 1) NOT NULL,

        /* --- Cle metier de la prevision ----------------------------------- */

        -- Jour de la maille PREDITE, toujours a minuit.
        date_plage           date            NOT NULL,

        -- Rang 1-indexe du creneau DANS la journee, meme convention qu'au
        -- reel : la valeur 1 designe le premier creneau (00:00). La convention
        -- depend de `niveau_agregation` et n'est jamais devinee.
        -- NULL a la maille 'jour' : il n'y a pas de creneau a designer.
        plage_horaire_id     smallint        NULL,

        -- Bornes exactes de la periode predite. REDONDANTES avec
        -- (date_plage, plage_horaire_id, niveau_agregation) : elles evitent au
        -- dashboard de reconstruire les periodes. NULL a la maille 'jour', ou
        -- `date_plage` designe deja la journee entiere a elle seule.
        heure_debut          datetime2(0)    NULL,
        heure_fin            datetime2(0)    NULL,

        niveau_agregation    varchar(10)     NOT NULL,

        -- Identifiant projet du produit (1..46), issu de
        -- data/referentiel/produits.csv. Jamais deduit d'un ordre SQL.
        produit_id           smallint        NOT NULL,

        /* --- Sortie du moteur --------------------------------------------- */

        -- Valeur rendue par le moteur, RECOPIEE telle quelle. Pas de clip, pas
        -- de max(0, .), pas de fillna(0) dans cette couche. `float` (et non
        -- decimal) parce que le moteur produit un double IEEE-754 et que tout
        -- arrondi de stockage falsifierait la comparaison au reel.
        -- NULL <=> statut de refus. NULL n'est PAS zero : 0.0 est une prevision
        -- d'activite nulle, NULL est l'ABSENCE de prevision.
        prediction           float           NULL,

        -- Statut exact de ResultatPrevision (ensemble ferme STATUTS_RESULTAT).
        statut               varchar(32)     NOT NULL,

        -- Message du moteur, obligatoire des qu'il y a refus (l'invariant est
        -- porte par ResultatPrevision, la table ne le contredit pas). Il
        -- conserve notamment les avertissements de calendrier non couvert.
        message              nvarchar(1000)  NULL,

        /* --- Metadonnees d'ecriture (jamais des features) ------------------ */

        -- Instant d'ENREGISTREMENT de la ligne, pas l'instant predit :
        --     date_creation = 08:01:37  /  heure_debut = 08:00:00
        -- signifie que la prevision de 08:00-08:15 a ete ecrite a 08:01:37.
        -- Posee a l'INSERT, JAMAIS reecrite.
        date_creation        datetime2(3)    NOT NULL,

        -- Reecrite a chaque UPDATE qui change effectivement la sortie du
        -- moteur (prediction / statut / message). Un rejeu a l'identique ne la
        -- touche pas : sinon l'idempotence serait vraie pour la valeur et
        -- fausse pour les metadonnees.
        date_derniere_maj    datetime2(3)    NOT NULL,

        CONSTRAINT PK_monitoring_predictions PRIMARY KEY NONCLUSTERED (prediction_id),

        -- 'hors_perimetre' est volontairement absent : c'est un STATUT.
        CONSTRAINT CK_predictions_niveau
            CHECK (niveau_agregation IN ('15min', 'heure', 'jour')),

        -- La forme de la ligne doit correspondre a sa maille : c'est ce qui
        -- interdit structurellement d'ecrire un slot 1..96 pour la maille heure.
        -- La branche 'jour' est EXCLUSIVE dans les deux sens : elle exige les
        -- trois colonnes NULL, ce qui interdit structurellement de fabriquer
        -- un faux creneau 1..96 pour une prevision journaliere ; et les deux
        -- branches cadencees exigent les trois colonnes NON NULL, ce qui
        -- interdit une ligne 15min sans creneau.
        CONSTRAINT CK_predictions_forme_maille CHECK
        (
            (niveau_agregation = 'jour'
                AND plage_horaire_id IS NULL
                AND heure_debut IS NULL
                AND heure_fin IS NULL)
         OR (niveau_agregation = 'heure'
                AND plage_horaire_id BETWEEN 1 AND 24
                AND heure_debut IS NOT NULL
                AND heure_fin IS NOT NULL)
         OR (niveau_agregation = '15min'
                AND plage_horaire_id BETWEEN 1 AND 96
                AND heure_debut IS NOT NULL
                AND heure_fin IS NOT NULL)
        ),

        -- L'invariant central de ResultatPrevision, redit par SQL : une valeur
        -- si et seulement si le statut est 'ok'. Une ligne 'ok' sans valeur ou
        -- un refus a 0 est donc IMPOSSIBLE, meme par une ecriture directe.
        CONSTRAINT CK_predictions_valeur_si_ok CHECK
        (
            (statut = 'ok'  AND prediction IS NOT NULL)
         OR (statut <> 'ok' AND prediction IS NULL)
        ),

        -- Un refus muet arriverait sans raison au dashboard.
        CONSTRAINT CK_predictions_message_si_refus CHECK
        (
            statut = 'ok' OR (message IS NOT NULL AND LEN(LTRIM(RTRIM(message))) > 0)
        )
    );

    /* --- CLE METIER / IDEMPOTENCE ------------------------------------------
     * Une prevision est unique pour (produit, maille, date, creneau). A la
     * maille 'jour' le creneau est NULL : SQL Server traite tous les NULL
     * comme EGAUX dans un index UNIQUE, ce qui donne exactement le grain
     * voulu -- une seule ligne par produit et par jour. Le grain reste donc
     * celui de chaque maille, sans doublon logique entre 15min, heure et jour
     * (le niveau est la premiere colonne de la cle). La
     * contrainte est portee par SQL et pas seulement par du code Python :
     * deux ordonnanceurs concurrents ne peuvent pas dupliquer une maille.
     * L'ordre des colonnes est le calque exact de UX_monitoring_agregat, pour
     * que la jointure reel <-> prevision soit un balayage aligne.
     * -------------------------------------------------------------------- */
    CREATE UNIQUE CLUSTERED INDEX UX_predictions_maille
        ON dbo.monitoring_predictions
           (niveau_agregation, produit_id, date_plage, plage_horaire_id);

    -- Support du dashboard : « toutes les previsions d'une maille sur une
    -- fenetre de dates », cote a cote avec le reel.
    CREATE NONCLUSTERED INDEX IX_predictions_niveau_date
        ON dbo.monitoring_predictions (niveau_agregation, date_plage)
        INCLUDE (produit_id, plage_horaire_id, prediction, statut);
END;
GO
