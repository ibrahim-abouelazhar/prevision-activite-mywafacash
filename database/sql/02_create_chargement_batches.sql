/* ===========================================================================
 * 02_create_chargement_batches.sql
 * ---------------------------------------------------------------------------
 * Journal des lots d'alimentation de dbo.raw_transactions.
 *
 * Table PUREMENT TECHNIQUE : elle simule le fait que, en production, les
 * transactions arrivent progressivement. Elle n'existera pas dans la base
 * reelle et aucune brique metier du pipeline ne doit en dependre.
 *
 * Elle repond a trois questions operationnelles :
 *   - quels lots ont deja ete charges ?
 *   - combien de lignes chaque lot a-t-il reellement inserees (hors doublons) ?
 *   - quelle fenetre temporelle chaque lot couvre-t-il ?
 * =========================================================================== */

SET ANSI_NULLS ON;
SET QUOTED_IDENTIFIER ON;
GO

IF OBJECT_ID('dbo.chargement_batches', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.chargement_batches
    (
        _batch_id        varchar(64)   NOT NULL,

        -- Lignes presentees par le lot.
        lignes_lues      bigint        NOT NULL,

        -- Lignes reellement inserees. lignes_lues - lignes_inserees = doublons
        -- rejetes par l'idempotence (rejeu d'un lot deja charge).
        lignes_inserees  bigint        NOT NULL,

        -- Bornes temporelles couvertes par le lot (NULL si lot vide).
        date_op_min      datetime2(0)  NULL,
        date_op_max      datetime2(0)  NULL,

        demarre_le       datetime2(3)  NOT NULL,
        termine_le       datetime2(3)  NOT NULL,

        CONSTRAINT PK_chargement_batches PRIMARY KEY CLUSTERED (_batch_id)
    );
END;
GO
