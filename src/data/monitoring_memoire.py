"""Ecrivain ``monitoring_activite_produits`` en memoire (etape P8-2).

    ####################################################################
    #  SUPPORT DE TEST — n'ecrit rien sur disque, rien en base         #
    ####################################################################

Meme CONTRAT que :class:`src.data.batch_agregation.EcrivainMonitoring`, meme
convention d'horodatage, meme semantique d'UPSERT — mais dans un DataFrame.

Pourquoi ce double existe
-------------------------
Les proprietes que P8-2 doit demontrer (idempotence, non double-comptage,
parite pandas/SQL) sont des proprietes de la LOGIQUE d'agregation, pas du
pilote ODBC. Les tester en memoire les rend rapides, deterministes et
executables sans instance SQL Server. Les memes proprietes sont ensuite
re-verifiees contre la vraie base par le script de validation.

Ce module ne contient AUCUNE logique d'agregation : il n'y a bien qu'une seule
implementation de l'agregation, dans :class:`AgregateurBatch`.
"""

from __future__ import annotations

import pandas as pd

from src.data.batch_agregation import CLE_AGREGAT, COLONNES_AGREGAT

#: Colonnes de la table cible telle que stockee en memoire, metadonnees
#: d'alimentation comprises.
COLONNES_TABLE = (*COLONNES_AGREGAT, "date_creation", "date_derniere_maj")


class EcrivainMemoire:
    """UPSERT idempotent dans un DataFrame interne."""

    def __init__(self) -> None:
        self.table = pd.DataFrame(
            {
                "date_plage": pd.Series(dtype="datetime64[ns]"),
                "plage_horaire_id": pd.Series(dtype="Int64"),
                "heure_debut": pd.Series(dtype="datetime64[ns]"),
                "heure_fin": pd.Series(dtype="datetime64[ns]"),
                "niveau_agregation": pd.Series(dtype="object"),
                "produit_id": pd.Series(dtype="int64"),
                "nb_transactions": pd.Series(dtype="int64"),
                "date_creation": pd.Series(dtype="datetime64[ns]"),
                "date_derniere_maj": pd.Series(dtype="datetime64[ns]"),
            }
        )[list(COLONNES_TABLE)]
        self._etats: dict[str, tuple[pd.Timestamp | None, int]] = {}
        #: Horloge injectable : les tests doivent pouvoir constater qu'un rejeu
        #: ne touche pas `date_derniere_maj`, ce qui suppose de maitriser le temps.
        self.horloge = pd.Timestamp("2026-01-01 00:00:00")

    def _cle_index(self, table: pd.DataFrame) -> pd.Index:
        """Cle metier serialisee. ``plage_horaire_id`` NULL est une valeur a
        part entiere (maille jour), pas une absence de cle."""
        return pd.Index(
            [
                "|".join(
                    (
                        str(r.niveau_agregation),
                        str(int(r.produit_id)),
                        pd.Timestamp(r.date_plage).strftime("%Y-%m-%d"),
                        "NULL"
                        if pd.isna(r.plage_horaire_id)
                        else str(int(r.plage_horaire_id)),
                    )
                )
                for r in table.itertuples(index=False)
            ]
        )

    def ecrire(self, agregat: pd.DataFrame, maintenant=None) -> dict[str, int]:
        compteurs = {"inserees": 0, "mises_a_jour": 0, "inchangees": 0}
        if agregat.empty:
            return compteurs

        instant = pd.Timestamp(maintenant) if maintenant is not None else self.horloge
        cles_existantes = self._cle_index(self.table)
        position = {cle: i for i, cle in enumerate(cles_existantes)}
        cles_entrantes = self._cle_index(agregat)

        nouvelles = []
        for cle, ligne in zip(cles_entrantes, agregat.itertuples(index=False)):
            if cle in position:
                i = self.table.index[position[cle]]
                if int(self.table.at[i, "nb_transactions"]) == int(
                    ligne.nb_transactions
                ):
                    # Rejeu a valeur identique : ni la mesure ni les
                    # metadonnees ne bougent. C'est ce qui rend l'idempotence
                    # observable jusque dans date_derniere_maj.
                    compteurs["inchangees"] += 1
                    continue
                self.table.at[i, "nb_transactions"] = int(ligne.nb_transactions)
                self.table.at[i, "date_derniere_maj"] = instant
                compteurs["mises_a_jour"] += 1
            else:
                nouvelles.append(
                    {
                        **{c: getattr(ligne, c) for c in COLONNES_AGREGAT},
                        # date_creation posee ICI et jamais reecrite ensuite.
                        "date_creation": instant,
                        "date_derniere_maj": instant,
                    }
                )
                compteurs["inserees"] += 1

        if nouvelles:
            ajout = pd.DataFrame(nouvelles)[list(COLONNES_TABLE)]
            ajout["plage_horaire_id"] = ajout["plage_horaire_id"].astype("Int64")
            ajout["produit_id"] = ajout["produit_id"].astype("int64")
            ajout["nb_transactions"] = ajout["nb_transactions"].astype("int64")
            self.table = (
                ajout
                if self.table.empty
                else pd.concat([self.table, ajout], ignore_index=True)
            )
        self.table = self.table.reset_index(drop=True)
        return compteurs

    def lire_etat(self, flux: str) -> tuple[pd.Timestamp | None, int]:
        return self._etats.get(flux, (None, 0))

    def ecrire_etat(
        self,
        flux: str,
        watermark_date_op: pd.Timestamp | None,
        watermark_row_id: int,
        transactions_lues: int,
    ) -> None:
        self._etats[flux] = (watermark_date_op, int(watermark_row_id))

    def reinitialiser_etat(self, flux: str) -> None:
        """Efface le watermark du flux. Reservé au rejeu DELIBERE : il permet
        de demontrer qu'un retraitement complet reproduit le meme etat."""
        self._etats.pop(flux, None)

    def snapshot(self) -> pd.DataFrame:
        """Copie triee par cle, pour comparaison."""
        return self.table.sort_values(list(CLE_AGREGAT)).reset_index(drop=True)
