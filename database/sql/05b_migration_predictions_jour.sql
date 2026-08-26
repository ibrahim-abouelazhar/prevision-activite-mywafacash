/* ===========================================================================
 * 05b_migration_predictions_jour.sql
 * ---------------------------------------------------------------------------
 * MIGRATION IDEMPOTENTE de dbo.monitoring_predictions vers le support de la
 * maille 'jour' (previsions des trois regles gelees de Classe 2 : mm7, mm56,
 * regle_paie).
 *
 * 05_create_monitoring_predictions.sql ne cree la table que si elle n'existe
 * PAS. Une base deja alimentee ne verrait donc jamais la nouvelle forme. Ce
 * script porte l'ALTER correspondant, et ne fait rien si la migration est
 * deja passee.
 *
 * Il ne SUPPRIME et ne MODIFIE aucune ligne existante : les previsions 15min
 * et heure deja ecrites restent valides mot pour mot apres migration (elles
 * satisfont les branches cadencees, inchangees).
 *
 * Ordre impose : l'index UNIQUE CLUSTERED porte plage_horaire_id, on ne peut
 * donc pas rendre la colonne NULLABLE tant qu'il existe. On le supprime, on
 * altere, on le recree a l'identique.
 * =========================================================================== */

SET ANSI_NULLS ON;
SET QUOTED_IDENTIFIER ON;
GO

IF OBJECT_ID('dbo.monitoring_predictions', 'U') IS NOT NULL
AND EXISTS (SELECT 1 FROM sys.columns
            WHERE object_id = OBJECT_ID('dbo.monitoring_predictions')
              AND name = 'plage_horaire_id'
              AND is_nullable = 0)
BEGIN
    PRINT 'Migration jour : demarrage.';

    /* 1. Les CHECK referencent les colonnes : ils tombent en premier. */
    IF OBJECT_ID('dbo.CK_predictions_forme_maille', 'C') IS NOT NULL
        ALTER TABLE dbo.monitoring_predictions DROP CONSTRAINT CK_predictions_forme_maille;
    IF OBJECT_ID('dbo.CK_predictions_niveau', 'C') IS NOT NULL
        ALTER TABLE dbo.monitoring_predictions DROP CONSTRAINT CK_predictions_niveau;

    /* 2. L'index de cle metier porte plage_horaire_id. */
    IF EXISTS (SELECT 1 FROM sys.indexes
               WHERE object_id = OBJECT_ID('dbo.monitoring_predictions')
                 AND name = 'UX_predictions_maille')
        DROP INDEX UX_predictions_maille ON dbo.monitoring_predictions;

    /* 3. Les trois colonnes de forme deviennent NULLABLE. Le TYPE est
     *    recopie a l'identique : un ALTER COLUMN qui changerait le type
     *    reecrirait silencieusement les 155 lignes existantes. */
    ALTER TABLE dbo.monitoring_predictions ALTER COLUMN plage_horaire_id smallint NULL;
    ALTER TABLE dbo.monitoring_predictions ALTER COLUMN heure_debut datetime2(0) NULL;
    ALTER TABLE dbo.monitoring_predictions ALTER COLUMN heure_fin datetime2(0) NULL;

    /* 4. CHECK reconstruits, dans la forme de 05_create (calque du reel). */
    ALTER TABLE dbo.monitoring_predictions ADD
        CONSTRAINT CK_predictions_niveau
            CHECK (niveau_agregation IN ('15min', 'heure', 'jour'));

    ALTER TABLE dbo.monitoring_predictions ADD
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
        );

    /* 5. Cle metier recreee a l'identique. SQL Server traite tous les NULL
     *    comme EGAUX dans un index UNIQUE : une seule ligne 'jour' par
     *    (produit, date) est donc garantie par la base, pas par du code. */
    CREATE UNIQUE CLUSTERED INDEX UX_predictions_maille
        ON dbo.monitoring_predictions
           (niveau_agregation, produit_id, date_plage, plage_horaire_id);

    PRINT 'Migration jour : terminee.';
END
ELSE
    PRINT 'Migration jour : deja appliquee (ou table absente), rien a faire.';
GO
