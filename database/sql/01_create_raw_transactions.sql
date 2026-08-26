/* ===========================================================================
 * 01_create_raw_transactions.sql
 * ---------------------------------------------------------------------------
 * Table source locale simulant la future table de transactions de production.
 *
 * PRINCIPE DIRECTEUR
 * ------------------
 *   raw_transactions = meme structure LOGIQUE que data/raw/MyWafacash.csv
 *
 * Les 5 colonnes du CSV sont reprises sous leur nom exact, sans ajout de
 * colonne metier, sans feature, et SANS produit_id (voir docs/source_transactions.md).
 * Les seules colonnes supplementaires sont des metadonnees TECHNIQUES
 * d'alimentation, prefixees `_`, qui n'existeront pas dans la table reelle et
 * ne doivent jamais etre lues par le pipeline metier.
 *
 * TYPES : justifies par le profilage reel du CSV (8 884 029 lignes, 0 NULL).
 *   MN_ref_op            longueur observee : 24 pour 100 % des lignes
 *   MN_id_carte          longueur observee : 19 pour 100 % des lignes
 *   Libelle_service_B3G  46 valeurs distinctes, max 50 caracteres
 *   MN_montant_source_M  [-7.00 ; 351 800.00], 2 decimales suffisent
 *   MN_date_op           format 'YYYY-MM-DD HH:MM:SS' pour 100 % des lignes,
 *                        aucune fraction de seconde observee -> datetime2(0)
 *
 * COLLATION : Latin1_General_BIN2 sur Libelle_service_B3G.
 *   Le libelle produit est une CLE METIER. Sous la collation par defaut de la
 *   base (French_CI_AS), 'Extourne' et 'EXTOURNE' seraient confondus par un
 *   GROUP BY, ce qui fusionnerait silencieusement deux produits distincts.
 *   La collation binaire garantit que le comptage des 46 produits en SQL est
 *   identique au comptage pandas. Les espaces finaux ('versement propre ') sont
 *   conserves TELS QUELS : leur nettoyage appartient a l'agregation
 *   (src/data/aggregation.py, .str.strip()), pas a l'ingestion.
 * =========================================================================== */

SET ANSI_NULLS ON;
SET QUOTED_IDENTIFIER ON;
GO

IF OBJECT_ID('dbo.raw_transactions', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.raw_transactions
    (
        /* --- Colonnes issues du CSV, noms et semantique preserves --------- */

        -- Reference de l'OPERATION. NON unique : 400 references portent 2 lignes
        -- (les deux jambes emission/reception d'une meme operation, ou une
        -- operation et son Extourne ulterieure). Ce n'est donc PAS une cle.
        MN_ref_op            char(24)        COLLATE Latin1_General_BIN2 NOT NULL,

        -- Horodatage de la transaction, seconde pleine, naif (sans fuseau).
        MN_date_op           datetime2(0)    NOT NULL,

        -- Identifiant du support/carte. Non unique (un client a plusieurs
        -- transactions). Longueur constante 19.
        MN_id_carte          char(19)        COLLATE Latin1_General_BIN2 NOT NULL,

        -- Libelle produit BRUT, espaces finaux inclus. Cle metier.
        Libelle_service_B3G  nvarchar(60)    COLLATE Latin1_General_BIN2 NOT NULL,

        -- Montant. Peut etre negatif (min observe : -7.00).
        MN_montant_source_M  decimal(12, 2)  NOT NULL,

        /* --- Metadonnees techniques d'alimentation (hors contrat metier) --- */

        -- Cle de surrogation. Le CSV ne fournit AUCUN identifiant de ligne
        -- utilisable (voir MN_ref_op ci-dessus) ; on n'en invente donc pas un
        -- de nature metier, on ajoute un compteur purement technique.
        _row_id              bigint          IDENTITY(1, 1) NOT NULL,

        -- Empreinte deterministe des 5 colonnes CSV. C'est ELLE qui porte
        -- l'idempotence : reinjecter un lot deja charge ne cree pas de doublon.
        -- SHA2_256 sur la concatenation separee par un caractere non imprimable
        -- (U+001F) qui ne peut pas apparaitre dans les donnees.
        _hash_ligne          binary(32)      NOT NULL,

        -- Lot d'alimentation ayant insere la ligne (simulation de l'arrivee
        -- progressive des transactions).
        _batch_id            varchar(64)     NOT NULL,

        -- Date d'insertion technique.
        _chargee_le          datetime2(3)    NOT NULL
                                             CONSTRAINT DF_raw_transactions_chargee_le
                                             DEFAULT (SYSUTCDATETIME()),

        CONSTRAINT PK_raw_transactions PRIMARY KEY NONCLUSTERED (_row_id),

        -- Contrainte d'unicite portant l'idempotence du chargement.
        CONSTRAINT UQ_raw_transactions_hash UNIQUE NONCLUSTERED (_hash_ligne)
    );

    -- Index clusterise sur le temps : toutes les requetes d'agregation en aval
    -- filtreront par fenetre temporelle. Non unique (plusieurs transactions
    -- partagent la meme seconde).
    CREATE CLUSTERED INDEX IX_raw_transactions_date_op
        ON dbo.raw_transactions (MN_date_op);

    -- Support du futur GROUP BY (produit, fenetre) de monitoring_activite_produits.
    CREATE NONCLUSTERED INDEX IX_raw_transactions_produit_date
        ON dbo.raw_transactions (Libelle_service_B3G, MN_date_op);

    -- Support du suivi et du rejeu par lot.
    CREATE NONCLUSTERED INDEX IX_raw_transactions_batch
        ON dbo.raw_transactions (_batch_id);
END;
GO
