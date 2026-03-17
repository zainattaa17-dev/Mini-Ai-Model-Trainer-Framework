#   Mini AI Model Trainer Framework
#   Demonstrates: OOP — Abstraction, Inheritance, Composition,
#   Aggregation, Polymorphism, super(), Magic Methods

from abc import ABC, abstractmethod

# 1. ModelConfig  (Composition object)
#   Stored inside every model (composition)
#   repr__ magic method

class ModelConfig:
    """Stores hyperparameters for a model."""

    def __init__(self, model_name: str, learning_rate: float = 0.01, epochs: int = 10):
        # Instance attributes
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.epochs = epochs

    # Magic method (__repr__)
    def __repr__(self) -> str:
        return (
            f"[Config] {self.model_name:<15} | "
            f"lr={self.learning_rate} | "
            f"epochs={self.epochs}"
        )

# 2. BaseModel  (Abstract Base Class)
#    → Abstraction via @abstractmethod
#    → Class attribute: model_count

class BaseModel(ABC):
    """Abstract base class — every model must implement train() & evaluate()."""

    # Class attribute shared across all instances
    model_count: int = 0

    def __init__(self, config: ModelConfig):
        # Composition: BaseModel OWNS a ModelConfig instance
        self.config = config
        BaseModel.model_count += 1     # update class attribute on every new model

    # Abstract methods — child classes MUST override these
    @abstractmethod
    def train(self, data) -> None:
        pass

    @abstractmethod
    def evaluate(self, data) -> None:
        pass

# 3. LinearRegressionModel  (Concrete Model)
#     Single inheritance from BaseModel
#     Calls super().__init__()
#     Overrides train() and evaluate()
class LinearRegressionModel(BaseModel):
    """Linear Regression implementation of BaseModel."""

    def __init__(self, config: ModelConfig):
        # super() — calls parent __init__ so config & model_count are handled
        super().__init__(config)

    def train(self, data) -> None:
        """Method overriding — LinearRegression-specific training logic."""
        n_samples = len(data)
        print(
            f"LinearRegression: Training on {n_samples} samples "
            f"for {self.config.epochs} epochs "
            f"(lr={self.config.learning_rate})"
        )

    def evaluate(self, data) -> None:
        """Method overriding — returns a simulated MSE score."""
        print("LinearRegression: Evaluation MSE = 0.042")

# 4. NeuralNetworkModel  (Concrete Model)
#    Single inheritance from BaseModel
#    Extra instance attribute: layers
#    Calls super().__init__()
#    Overrides train() and evaluate() differently

class NeuralNetworkModel(BaseModel):
    """Neural Network implementation of BaseModel."""

    def __init__(self, config: ModelConfig, layers: list):
        # super() — reuses parent __init__
        super().__init__(config)
        # Extra instance attribute specific to NeuralNetwork
        self.layers = layers

    def train(self, data) -> None:
        """Method overriding — NeuralNetwork-specific training logic."""
        n_samples = len(data)
        print(
            f"NeuralNetwork {self.layers}: Training on {n_samples} samples "
            f"for {self.config.epochs} epochs "
            f"(lr={self.config.learning_rate})"
        )

    def evaluate(self, data) -> None:
        """Method overriding — returns a simulated accuracy score."""
        print("NeuralNetwork: Evaluation Accuracy = 91.5%")

# 5. DataLoader  (Independent class)
#    Holds the dataset
#    Passed into Trainer as aggregation
#    (Trainer uses DataLoader but does NOT own it)

class DataLoader:
    """Loads and holds a dataset for training/evaluation."""

    def __init__(self, data: list):
        # Instance attribute
        self.data = data

    def get_data(self) -> list:
        """Instance method — returns the stored dataset."""
        return self.data

# 6. Trainer  (Orchestrator)
#    Aggregation: receives DataLoader externally
#    Polymorphism: run() works with ANY BaseModel subclass
class Trainer:
    """Orchestrates the full pipeline: load → train → evaluate."""

    def __init__(self, model: BaseModel, data_loader: DataLoader):
        # Aggregation — Trainer does NOT create DataLoader; it's passed in
        self.model = model
        self.data_loader = data_loader

    def run(self) -> None:
        """
        Instance method demonstrating POLYMORPHISM:
        The same run() call dispatches to the correct train()/evaluate()
        depending on which model object is passed in.
        """
        name = self.model.config.model_name
        print(f"\n--- Training {name} ---")
        data = self.data_loader.get_data()
        self.model.train(data)      # polymorphic call
        self.model.evaluate(data)   # polymorphic call

# MAIN — Bring it all together

if __name__ == "__main__":

    # --- Create configs (composition objects) ---
    lr_config  = ModelConfig("LinearRegression", learning_rate=0.01,  epochs=10)
    nn_config  = ModelConfig("NeuralNetwork",    learning_rate=0.001, epochs=20)

    # repr__ in action
    print(lr_config)
    print(nn_config)

    # --- Instantiate models ---
    lr_model = LinearRegressionModel(config=lr_config)
    nn_model = NeuralNetworkModel(config=nn_config, layers=[64, 32, 1])

    # Class attribute — counts all BaseModel instances created
    print(f"Models created: {BaseModel.model_count}")

    # --- DataLoader (aggregation — exists independently of Trainer) ---
    data_loader = DataLoader(data=[1.0, 2.0, 3.0, 4.0, 5.0])

    # --- Trainers (polymorphism — same interface, different models) ---
    trainer_lr = Trainer(model=lr_model, data_loader=data_loader)
    trainer_nn = Trainer(model=nn_model, data_loader=data_loader)

    trainer_lr.run()   # calls LinearRegressionModel.train / .evaluate
    trainer_nn.run()   # calls NeuralNetworkModel.train / .evaluate