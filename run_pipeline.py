"""Master pipeline runner executing Phases 1 through 7 in sequence."""

from src.association_rules import run_association_rules_pipeline
from src.classification import run_classification_pipeline
from src.clustering import run_clustering_pipeline
from src.data_preprocessing import run_preprocessing_pipeline
from src.dimensionality_reduction import run_pca_pipeline
from src.eda import run_eda_pipeline
from src.ensemble_learning import run_ensemble_pipeline
from src.neural_network import run_neural_network_pipeline
from src.regression import run_regression_pipeline


def main() -> None:
    run_preprocessing_pipeline()
    run_eda_pipeline()
    run_regression_pipeline()
    run_classification_pipeline()
    run_clustering_pipeline()
    run_association_rules_pipeline()
    run_pca_pipeline()
    run_neural_network_pipeline()
    run_ensemble_pipeline()
    print("\nAll training, evaluation, and artifact generation pipelines completed!")


if __name__ == "__main__":
    main()
