/* ===========================================================================
 * 07_create_ref_produits.sql
 * ---------------------------------------------------------------------------
 * Referentiel produit en SQL, miroir EXACT de data/referentiel/produits.csv.
 *
 * PRINCIPE DIRECTEUR
 * ------------------
 *   dbo.ref_produits = meme contenu que data/referentiel/produits.csv
 *
 * Cette etape introduit le referentiel SQL EN PARALLELE du CSV. Le CSV reste
 * a ce stade la source de verite du code Python : rien ne lit encore cette
 * table. Elle ne fait donc, aujourd'hui, que rendre disponible en base une
 * information qui n'y etait pas.
 *
 * Aucune FOREIGN KEY n'est posee vers `monitoring_activite_produits`,
 * `monitoring_predictions` ou `monitoring_profils_produits` : ces trois tables
 * portent deja des `produit_id` ecrits avant l'existence de ce referentiel, et
 * une contrainte referentielle changerait leur comportement d'ecriture. Ce
 * raccordement, s'il est decide, appartient a une etape ulterieure.
 *
 * NOMMAGE DE LA COLONNE
 * ---------------------
 * Le CSV nomme la colonne `produit` ; elle est nommee `libelle` ici, par
 * coherence avec le vocabulaire deja employe dans le code (`libelle` designe
 * partout le nom metier du produit, `produit` designant l'entite elle-meme).
 * Le CONTENU est repris caractere pour caractere, sans normalisation.
 *
 * TYPES
 * -----
 *   produit_id  smallint      identifiants projet 1..46, definis par le CSV et
 *                             jamais deduits d'un ordre SQL ou d'un ROW_NUMBER.
 *                             Meme type que `produit_id` des tables 03/05/06.
 *   libelle     nvarchar(60)  46 valeurs, longueur max observee 50 caracteres.
 *                             Meme type et meme largeur que
 *                             `raw_transactions.Libelle_service_B3G`.
 *
 * COLLATION : Latin1_General_BIN2 sur `libelle`, IDENTIQUE a celle de
 *   `raw_transactions.Libelle_service_B3G` (script 01). C'est indispensable :
 *   sous la collation de la base (French_CI_AS) une future jointure entre les
 *   deux colonnes leverait une erreur de conflit de collation, et surtout
 *   'Extourne' et 'EXTOURNE' y seraient confondus, ce qui fusionnerait
 *   silencieusement deux produits distincts. La contrainte UNIQUE ci-dessous
 *   est donc, elle aussi, sensible a la casse et aux accents.
 *
 * ATTENTION : les libelles du CSV sont NETTOYES (sans espace final), alors que
 *   `raw_transactions` conserve les libelles BRUTS ('versement propre ' avec
 *   espace final). Une jointure directe entre les deux colonnes ne matcherait
 *   donc pas 100 % des lignes sans un LTRIM/RTRIM cote transactions, exactement
 *   comme le fait deja `src/data/aggregation.py`. Ce n'est pas corrige ici :
 *   le referentiel doit rester le miroir du CSV.
 *
 * REJOUABILITE : la DDL est gardee par `IF OBJECT_ID(...) IS NULL`, comme les
 *   scripts 01 a 06. Un second passage ne fait rien et n'efface aucune donnee.
 *   Le script ne contient AUCUN INSERT : l'alimentation est faite depuis le
 *   CSV, seule source, et non par des valeurs recopiees a la main ici.
 * =========================================================================== */

SET ANSI_NULLS ON;
SET QUOTED_IDENTIFIER ON;
GO

IF OBJECT_ID('dbo.ref_produits', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.ref_produits
    (
        -- Identifiant projet du produit (1..46), defini par
        -- data/referentiel/produits.csv.
        produit_id  smallint      NOT NULL,

        -- Libelle metier du produit, repris tel quel du CSV.
        libelle     nvarchar(60)  COLLATE Latin1_General_BIN2 NOT NULL,

        CONSTRAINT PK_ref_produits PRIMARY KEY CLUSTERED (produit_id),

        -- Deux produits ne peuvent pas porter le meme nom. Sensible a la casse
        -- et aux accents du fait de la collation binaire.
        CONSTRAINT UQ_ref_produits_libelle UNIQUE NONCLUSTERED (libelle),

        -- Un libelle vide n'est pas un libelle. NOT NULL ne l'interdit pas.
        CONSTRAINT CK_ref_produits_libelle_non_vide
            CHECK (LEN(libelle) > 0),

        -- Les identifiants du referentiel sont strictement positifs. La borne
        -- haute n'est VOLONTAIREMENT pas fixee a 46 : le referentiel doit
        -- pouvoir accueillir un 47e produit sans migration de contrainte.
        CONSTRAINT CK_ref_produits_id_positif
            CHECK (produit_id >= 1)
    );
END;
GO
