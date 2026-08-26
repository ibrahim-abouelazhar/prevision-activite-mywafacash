/* ===========================================================================
 * 03_create_monitoring_activite_produits.sql
 * ---------------------------------------------------------------------------
 * Table CIBLE du batch d'agregation (etape P8-2).
 *
 *     dbo.raw_transactions  --[ batch ]-->  dbo.monitoring_activite_produits
 *                                                     |
 *                                                     v
 *                                        src/data/adaptateur_sql.py (P8-1B)
 *
 * Elle porte l'activite OBSERVEE, agregee par produit et par periode. Elle ne
 * porte AUCUNE feature ML et AUCUNE prevision : le moteur les calcule en aval,
 * a partir de cette table, et ne les y reecrit jamais.
 *
 * MAILLE : portee par `niveau_agregation`, dictee par le registre de routage
 * (config/routage_produits.yaml), jamais devinee ici.
 *   '15min' -> plage_horaire_id dans [1, 96]
 *   'heure' -> plage_horaire_id dans [1, 24]
 *   'jour'  -> plage_horaire_id / heure_debut / heure_fin NULL
 *
 * Les 25 produits hors perimetre et les 3 produits de Classe 2 sont stockes a
 * la maille 'jour'. C'est une convention de STOCKAGE pour le monitoring : elle
 * ne fait pas d'eux des produits ML. Le moteur continue de repondre
 * statut='hors_perimetre', prediction=None pour les 25 premiers.
 * =========================================================================== */

SET ANSI_NULLS ON;
SET QUOTED_IDENTIFIER ON;
GO

IF OBJECT_ID('dbo.monitoring_activite_produits', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.monitoring_activite_produits
    (
        /* --- Cle metier de l'agregat -------------------------------------- */

        -- Jour mesure, toujours a minuit. A la maille 'jour', il designe le
        -- jour entier a lui seul.
        date_plage           date            NOT NULL,

        -- Rang 1-indexe du creneau DANS la journee. NULL a la maille 'jour'.
        -- 1-indexe et non 0-indexe : convention posee en P8-1B section 3 et
        -- lue telle quelle par l'adaptateur.
        plage_horaire_id     smallint        NULL,

        -- Bornes du creneau. REDONDANTES avec (date_plage, plage_horaire_id) :
        -- l'adaptateur s'en sert comme d'un CONTROLE, jamais comme d'une
        -- source. En cas de desaccord il refuse la ligne.
        heure_debut          datetime2(0)    NULL,
        heure_fin            datetime2(0)    NULL,

        -- Maille. Ce n'est PAS un statut : 'hors_perimetre' n'a rien a faire
        -- ici, il appartient au registre de routage.
        niveau_agregation    varchar(10)     NOT NULL,

        -- Identifiant projet du produit (1..46), defini par
        -- data/referentiel/produits.csv. Jamais deduit d'un ordre SQL.
        produit_id           smallint        NOT NULL,

        /* --- Mesure -------------------------------------------------------- */

        -- COUNT(*) des transactions de la periode. Un comptage : jamais
        -- negatif, et 0 est un VRAI zero (absence d'activite), pas un inconnu.
        nb_transactions      int             NOT NULL,

        /* --- Colonnes de la table metier NON utilisees par le ML ----------- */
        -- Presentes pour rester fidele au schema cible, laissees a NULL : le
        -- moteur est entraine sur un panel national tous canaux confondus, et
        -- inventer une valeur ici fabriquerait de la donnee.
        pay_id               int             NULL,
        region_id            int             NULL,
        ville_id             int             NULL,
        secteur_id           int             NULL,
        montant_total        decimal(18, 2)  NULL,

        /* --- Metadonnees d'alimentation (jamais des features) -------------- */

        -- Posee a l'INSERT, JAMAIS reecrite ensuite.
        date_creation        datetime2(3)    NOT NULL,

        -- Reecrite a chaque UPDATE qui change effectivement nb_transactions.
        date_derniere_maj    datetime2(3)    NOT NULL,

        CONSTRAINT CK_monitoring_niveau
            CHECK (niveau_agregation IN ('15min', 'heure', 'jour')),

        -- Le comptage ne peut pas etre negatif : la contrainte est posee au
        -- plus pres de la donnee, pas seulement dans le code Python.
        CONSTRAINT CK_monitoring_nb_transactions
            CHECK (nb_transactions >= 0),

        -- La forme de la ligne doit correspondre a sa maille. C'est cette
        -- contrainte qui interdit structurellement de fabriquer des creneaux
        -- 15min pour un produit 'jour'.
        CONSTRAINT CK_monitoring_forme_maille CHECK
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
        )
    );

    -- Cle d'unicite de l'agregat, et support de l'UPSERT du batch.
    -- plage_horaire_id est NULLABLE : un index UNIQUE classique traiterait
    -- alors tous les NULL comme egaux entre eux, ce qui est justement ce que
    -- l'on veut ici (une seule ligne par produit et par jour a la maille
    -- 'jour'). SQL Server le fait nativement.
    CREATE UNIQUE CLUSTERED INDEX UX_monitoring_agregat
        ON dbo.monitoring_activite_produits
           (niveau_agregation, produit_id, date_plage, plage_horaire_id);

    -- Support de la lecture du moteur et du dashboard : « toute l'activite
    -- d'une maille sur une fenetre de dates ».
    CREATE NONCLUSTERED INDEX IX_monitoring_niveau_date
        ON dbo.monitoring_activite_produits (niveau_agregation, date_plage)
        INCLUDE (produit_id, plage_horaire_id, nb_transactions);
END;
GO
