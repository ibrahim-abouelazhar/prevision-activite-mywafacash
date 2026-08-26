/* ===========================================================================
 * 04_create_batch_agregation_etat.sql
 * ---------------------------------------------------------------------------
 * Etat du batch d'agregation (etape P8-2) : jusqu'ou a-t-il deja traite ?
 *
 * POURQUOI CETTE TABLE N'EST PAS UN COMPTEUR DE LIGNES
 * ----------------------------------------------------
 * Le reflexe « j'ai deja traite N lignes, je reprends a N+1 » est faux ici :
 * il suppose un ordre de lecture stable, ce que ni le CSV ni SQL ne
 * garantissent, et il casse des qu'un lot est recharge. On memorise donc une
 * POSITION dans la donnee, pas une quantite lue.
 *
 * DEUX BORNES, PAS UNE
 * --------------------
 * `watermark_date_op`  : jusqu'ou le TEMPS a ete traite. C'est la borne qui
 *                        pilote le decoupage des lots, parce que c'est elle
 *                        qui correspond a la maille des agregats.
 * `watermark_row_id`   : le plus grand `_row_id` vu sous cette borne
 *                        temporelle. Il ne sert pas a decouper les lots : il
 *                        sert a DETECTER qu'une ligne a ete inseree APRES coup
 *                        dans une fenetre temporelle deja traitee (arrivee en
 *                        retard, rechargement partiel). Cette detection est
 *                        possible parce que `_row_id` est IDENTITY, donc
 *                        strictement croissant a l'insertion.
 *
 * Aucune de ces deux bornes ne dedoublonne quoi que ce soit sur MN_ref_op :
 * deux transactions distinctes portant la meme reference ont deux `_row_id`
 * distincts et sont comptees deux fois, comme elles doivent l'etre.
 *
 * Table TECHNIQUE de simulation locale : en production, l'etat du batch sera
 * porte par l'ordonnanceur reel. Aucune brique metier ne doit en dependre.
 * =========================================================================== */

SET ANSI_NULLS ON;
SET QUOTED_IDENTIFIER ON;
GO

IF OBJECT_ID('dbo.batch_agregation_etat', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.batch_agregation_etat
    (
        -- Un seul etat par « flux » d'agregation. Permet de faire cohabiter
        -- une simulation et un futur flux de production sans les melanger.
        flux                 varchar(64)     NOT NULL,

        -- Borne haute (INCLUSE) du temps deja traite. NULL = rien traite.
        watermark_date_op    datetime2(0)    NULL,

        -- Plus grand _row_id observe sous watermark_date_op. 0 = rien traite.
        watermark_row_id     bigint          NOT NULL CONSTRAINT DF_batch_etat_row_id DEFAULT (0),

        -- Compteurs cumules, purement informatifs (journal d'exploitation).
        batchs_executes      int             NOT NULL CONSTRAINT DF_batch_etat_nb DEFAULT (0),
        transactions_lues    bigint          NOT NULL CONSTRAINT DF_batch_etat_lues DEFAULT (0),

        maj_le               datetime2(3)    NOT NULL,

        CONSTRAINT PK_batch_agregation_etat PRIMARY KEY CLUSTERED (flux)
    );
END;
GO
