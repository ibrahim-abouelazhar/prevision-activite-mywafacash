/* ===========================================================================
 * 08_create_batch_temps_reel_etat.sql
 * ---------------------------------------------------------------------------
 * Etat du worker d'agregation TEMPS REEL (production V1).
 *
 * POURQUOI UNE SECONDE TABLE D'ETAT
 * ---------------------------------
 * `dbo.batch_agregation_etat` (P8-2) reste INTACTE : elle porte les flux de
 * simulation et de demonstration, et son `watermark_date_op` y DECOUPE les
 * lots — la borne basse d'un lot est le watermark du flux.
 *
 * La production temps reel ne decoupe plus ainsi. Sa fenetre est calculee a
 * chaque cycle sur l'horloge du serveur, et sur elle seule :
 *
 *     T           = horloge reelle du cycle
 *     borne_debut = T - 30 minutes
 *     borne_fin   = T
 *
 * Les deux mecanismes ne peuvent pas cohabiter dans une meme ligne sans que
 * l'un des deux mente sur ce qu'il decrit. D'ou deux tables, et non une
 * colonne de plus dans l'ancienne.
 *
 * CE QUE CETTE TABLE N'EST PAS
 * ----------------------------
 * Elle ne pilote AUCUN decoupage. Le worker n'y lira qu'une seule valeur,
 * `dernier_row_id`, et pour un seul usage : detecter les lignes insérées
 * APRES coup dont l'horodatage tombe HORS de la fenetre courante --
 *
 *     _row_id > dernier_row_id  ET  MN_date_op <= T - 30 minutes
 *
 * -- les lignes tardives dont l'horodatage tombe DANS la fenetre etant, elles,
 * deja relues par la fenetre glissante a chaque cycle.
 *
 * `derniere_borne_fin` n'est JAMAIS relue par le worker. C'est une information
 * de COUVERTURE, ecrite pour l'API, qui en a besoin pour distinguer
 * « periode couverte, zero transaction » (0) de « periode non couverte »
 * (null). La relire pour calculer une fenetre reintroduirait exactement le
 * watermark de pilotage que cette architecture ecarte.
 *
 * SEMANTIQUE DE `dernier_row_id` — ET SON RISQUE ASSUME
 * ----------------------------------------------------
 * `dernier_row_id` = plus grand `_row_id` dont le traitement a ete ECRIT avec
 * succes dans `monitoring_activite_produits`. Il est avance au MAX des
 * `_row_id` observes, sans marge de securite et sans exigence de contiguite
 * (decision D-2, option (a)).
 *
 * Le risque est reel et documente ici plutot que corrige : `IDENTITY` garantit
 * l'ordre d'ALLOCATION, pas l'ordre de COMMIT. Sous insertions concurrentes,
 * une ligne de `_row_id` 1049 peut devenir visible APRES la ligne 1050. Un
 * cycle qui aurait vu 1050 et avance `dernier_row_id` a 1050 ne verrait alors
 * plus jamais 1049 par la clause `_row_id > dernier_row_id`.
 *
 * Ce risque est accepte parce que le filet principal n'est pas cette colonne
 * mais la FENETRE GLISSANTE : la ligne 1049 sera relue tant que son
 * `MN_date_op` reste dans les 30 dernieres minutes. Le defaut ne se
 * materialise donc que pour une ligne A LA FOIS ancienne (horodatee hors
 * fenetre) ET lente a commiter (plus d'un cycle). Aucune contiguite n'est
 * exigee par ailleurs : les trous d'IDENTITY (rollback, redemarrage, saut de
 * cache) sont sans effet, le code ne fait que des `>` et des `max`.
 *
 * VERROUILLAGE
 * ------------
 * Aucune colonne de verrou n'est posee ici : l'exclusion mutuelle des workers
 * passera par `sp_getapplock`, nomme sur le `flux`. Un verrou porte par une
 * ligne de table survivrait a un processus tue ; un verrou de session, non.
 * =========================================================================== */

SET ANSI_NULLS ON;
SET QUOTED_IDENTIFIER ON;
GO

IF OBJECT_ID('dbo.batch_temps_reel_etat', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.batch_temps_reel_etat
    (
        -- Un etat par flux. Isole production, recette et tests sur une meme
        -- base, et nomme le verrou applicatif du worker.
        flux                    varchar(64)   NOT NULL,

        -- Plus grand _row_id dont le traitement a ete ECRIT avec succes.
        -- 0 = rien traite. JAMAIS avance par un cycle en echec.
        dernier_row_id          bigint        NOT NULL
            CONSTRAINT DF_btr_row_id DEFAULT (0),

        -- T (horloge serveur) du dernier cycle REUSSI, c'est-a-dire la borne
        -- haute de la fenetre alors traitee. ENREGISTREMENT de couverture,
        -- destine a l'API ; jamais une borne de calcul.
        -- NULL = aucun cycle n'a encore reussi.
        derniere_borne_fin      datetime2(0)  NULL,

        -- Derniere TENTATIVE, succes ou echec. Signal de vivacite : un
        -- processus tue ne peut pas ecrire `statut = 'erreur'`, mais son
        -- silence se lit ici. `statut` seul ne renseigne donc pas sur la
        -- sante du worker ; le couple (statut, derniere_execution) si.
        derniere_execution      datetime2(3)  NOT NULL,

        statut                  varchar(16)   NOT NULL
            CONSTRAINT DF_btr_statut DEFAULT ('jamais_execute'),

        -- Cause de l'echec. NULL hors echec : un message orphelin survivant a
        -- une reprise reussie ferait croire a un incident en cours.
        message                 varchar(500)  NULL,

        -- Compteurs cumules, supervision uniquement. Aucune brique metier ne
        -- doit en dependre.
        cycles_executes         int           NOT NULL
            CONSTRAINT DF_btr_cycles DEFAULT (0),
        transactions_traitees   bigint        NOT NULL
            CONSTRAINT DF_btr_tx DEFAULT (0),

        CONSTRAINT PK_batch_temps_reel_etat PRIMARY KEY CLUSTERED (flux),

        CONSTRAINT CK_btr_statut
            CHECK (statut IN ('ok', 'erreur', 'jamais_execute')),

        -- Un echec s'explique ; un succes ne traine pas de message.
        CONSTRAINT CK_btr_message_si_erreur CHECK
        (
               (statut =  'erreur' AND message IS NOT NULL
                                   AND LEN(LTRIM(RTRIM(message))) > 0)
            OR (statut <> 'erreur' AND message IS NULL)
        ),

        -- Rend structurellement impossible l'etat « traite avec succes, mais
        -- on ne sait pas jusqu'a quand » — celui qui ferait afficher a l'API
        -- des zeros sans couverture connue.
        CONSTRAINT CK_btr_borne_si_ok
            CHECK (statut <> 'ok' OR derniere_borne_fin IS NOT NULL),

        CONSTRAINT CK_btr_row_id_positif
            CHECK (dernier_row_id >= 0),

        CONSTRAINT CK_btr_compteurs
            CHECK (cycles_executes >= 0 AND transactions_traitees >= 0)
    );
END;
GO

/* Aucun index secondaire : la table porte une poignee de lignes (une par
 * flux) et tout acces est un `WHERE flux = ?`, donc un seek sur la cle
 * primaire clusterisee. Un index de plus ne serait jamais utilise et couterait
 * une ecriture supplementaire a chaque cycle, soit toutes les 2 minutes. */
