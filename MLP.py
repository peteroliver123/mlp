import numpy as np
from Weight import Weight
from Node import Node

class MLP:
    LEARNING_RATE = 0.05
    def __init__(self, num_input_units, num_hidden_units, num_output_units, examples):
        self.num_input_units = num_input_units
        self.num_hidden_units = num_hidden_units
        self.num_output_units = num_output_units
        self.examples = examples

        # Calculated
        self.total_nodes = self.num_output_units + self.num_hidden_units + self.num_input_units
        self.num_examples = len(self.examples)
        self.weights = np.random.uniform(-1, 1, size=(self.total_nodes, self.total_nodes))
        self.nodes_array = [Node(i) for i in range(0, self.total_nodes)]
        self.sum_of_weighted_inputs_array = [0 for _ in range(0, self.total_nodes)]
        self.outputs = [0 for _ in range(0, self.total_nodes)]
        self.deltas = [0 for _ in range(0, self.total_nodes)]
        self.biases = [np.random.uniform(-0.1, 0.1) for _ in range(0, self.total_nodes)]

    ### BACKWARD PASS & LEARNING FUNCTIONS ###
    def weight_update(self, index):
        self.biases[index] += self.LEARNING_RATE * self.deltas[index]
        for weight in self.nodes_array[index].weights_backward:
            self.weights[weight.start_node][weight.end_node] += self.delta_rule(self.deltas[index], self.outputs[weight.start_node])

    ### FORWARD PASS FUNCTIONS ###
    def get_output(self, index, weighted_sum, activation_function):
        self.outputs[index] = activation_function(weighted_sum)

    def get_weighted_sum(self, index):
        weighted_sum = self.biases[index]
        for weight in self.nodes_array[index].weights_backward:
            weighted_sum += (self.outputs[weight.start_node] * self.weights[weight.start_node][weight.end_node])
        self.sum_of_weighted_inputs_array[index] = weighted_sum
        return weighted_sum

    ### UTILITY FUNCTIONS ###
    def delta_rule(self, delta_j, x_i):
        return self.LEARNING_RATE * delta_j * x_i

    ### SETUP FUNCTIONS ###

    def weight_attaching(self):
        for i in range(0, self.num_input_units):
            input_n = self.nodes_array[i]
            for j in range(self.num_input_units, self.num_input_units + self.num_hidden_units):
                hidden_n = self.nodes_array[j]
                input_n.weights_forward.append(Weight(input_n.id, hidden_n.id))
                hidden_n.weights_backward.append(Weight(input_n.id, hidden_n.id))

        for k in range(self.num_input_units + self.num_hidden_units, self.total_nodes):
            output_n = self.nodes_array[k]
            for j in range(self.num_input_units, self.num_input_units + self.num_hidden_units):
                hidden_n = self.nodes_array[j]
                output_n.weights_backward.append(Weight(hidden_n.id, output_n.id))
                hidden_n.weights_forward.append(Weight(hidden_n.id, output_n.id))

    def verify_weight_attaching(self):
        for i in range(0, self.total_nodes):
            node = self.nodes_array[i]
            node.reveal_node()

    def verify_weight_init(self):
        print("[")
        for i in range(0, self.total_nodes):
            print("[", end="")
            for j in range(0, self.total_nodes):
                print(self.weights[i][j], "", end="")
            print("]")
        print("]")
        print("")