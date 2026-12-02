<h3>PyTorch Neural Network Classification using Linear Layers, Hyperbolic Tangent (tanh(x)) Activation Function, Stochastic Gradient Descent (SGD), and Mean Square Loss</h3>
<p>
This program classifies data from four uniformly-distributed sources.  Each source has ten properties that are uniformly distributed in a sub-interval of (0, 256].
Input samples are randomly taken from the ten regions for each class and are used as the input to the neural network after normalization.  The normalization
divides the input by 256, subtracts 0.5, and multiplies that by two, which produces a floating point number in [-1.0,1.0].
</p>
<img width="190" height="45" alt="image" src="https://github.com/user-attachments/assets/1a4a344b-f6c9-4e7a-a626-f72a86be0d88" />
<p>
The target is encoded to two outputs with class1 = (-1,-1), class2 = (-1,1), class3 = (1,-1), and class 4 = (1,1).  This corresponds to the 
hyperbolic tangent function, tanh(x), which has limits of -1 and 1 and is linear near 0.  It is also has a derivative which is a requirement for backpropagation.
The user can specify 1, 2, or 3 hidden layers with up to 20 features in each hidden layer.  So the input samples consist of the ten property values and the 
target encoded to two outputs in (-1,1).  The user can specifiy the number of epochs and the epoch sample size.  The user can also specify the learning rate and momentum hyperparameters.
After the network is trained, the Mean Square Error Loss per epoch is displayed.  The testing phase follows the training.  A different set of samples is presented to
the neural network.  The number of sample inputs for each class and the number of correct decisions is recorded.  The test results for each class and the totals 
are shown in a table.  The activation function used for each fully-connected layer is the hyberbolic tangent (tanh).  The Mean Square Error Loss function is used to determine
the output error and backpropagation is used to distribute the error to previous-layer weights and biases using partial derivatives and the chain rule of 
Differential Calculus.  PyTorch handles all this transparently to the user with Tensors and Autograd.  The Mean Square Error Loss function takes the squared difference
between the predicted outputs from the output layer and the target values.  It then takes the mean value of this sum as the error to backpropagate.  Again this is 
done under the covers; the Pytorch library handles all the details.
</p>
<p>
The classification results vary depending on the class property distribution.  It is hard to separate classes whose distributions overlap one another.  And the degree to
which each property can vary (its standard deviation) makes it harder to predict.  When the batch size was increased, some of the classes %correct went to zero.
When the batch size was decreased to one, those classes %correct increased.  The large batch sizes smooth the learning curve variation but decreases resolution
and some classes are harder to detect due to their degree of overlap with other classes.  The weights and biases are not corrected during backpropagation for every samples when the batch
size is greater than one.  This means that the weight and bias corrections are done less frequently.  Increasing the number of batches with the batch size set to one does 
increase the %correct up to a certain value and then it levels off with no further increase.
</p>
<p>
This program uses PyTorch (without a GPU), Python 3.13, Matplotlib, and Numpy.
</p>
<img width="307" height="281" alt="LinearReLUCrossEntropy1" src="https://github.com/user-attachments/assets/abb71ef3-ae02-4e2d-a34b-56e1d9810541" />
<br />
<img width="537" height="225" alt="forwardPropagationEquations" src="https://github.com/user-attachments/assets/2b7e3dc5-6641-4b76-93cd-af3c90a58163" />
<pre>
C:\Users\Thoma\eclipse-workspace\PyTorchTanhMSE\classify>linear_tanh_mse.py -h
usage: linear_tanh_mse [-h] {100,200,500,1000,2000,5000,10000} {1,2,10,16,32,64} {0.001,0.002,0.01,0.02} {0.5,0.6,0.7,0.8,0.9} {1,2,3} {10,15,20}

MLP neural network (Tanh, Mean Square Error Loss) for classification using PyTorch

positional arguments:
  {100,200,500,1000,2000,5000,10000}
                        the number of epochs for training and testing
  {1,2,10,16,32,64}     the batch size for training and testing
  {0.001,0.002,0.01,0.02}
                        learning rate hyperparameter for training
  {0.5,0.6,0.7,0.8,0.9}
                        momentum hyperparameter for training
  {1,2,3}               number of hidden layers, depth of MLP
  {10,15,20}            hidden layer width

options:
  -h, --help            show this help message and exit
</pre>

<h4>Class Property Distribution, Uniform, 10 properties, 4 classes</h4>
<img width="636" height="551" alt="image" src="https://github.com/user-attachments/assets/335716ae-a613-44a4-bb15-848daabf15e5" />
<pre>
C:\Users\Thoma\eclipse-workspace\PyTorchTanhMSE\classify>linear_tanh_mse.py 100 1 .001 .5 3 15
Using cpu device
Model: NeuralNetwork(
  (linear_tanh_stack): Sequential(
    (0): Linear(in_features=10, out_features=15, bias=True)
    (1): Tanh()
    (2): Linear(in_features=15, out_features=15, bias=True)
    (3): Tanh()
    (4): Linear(in_features=15, out_features=15, bias=True)
    (5): Tanh()
    (6): Linear(in_features=15, out_features=2, bias=True)
  )
)
Display the class distributions
Begin training the model: 2026-12-01 10:46:34.813209
**************************************************
**************************************************

Done training: 2026-12-01 10:46:38.118655
Elapsed time: 0:00:03.305446
Display the Mean Square Error Loss
Saved PyTorch Model State to data\linearTanhMSE.pth
Begin testing the model: 2026-12-01 10:48:11.186202

Done testing.  2026-12-01 10:48:11.234118
Elapsed time: 0:00:00.047916 Test Results:
|--------|--------|--------|--------|
|Class   |Count   |Correct |%Correct|
|--------|--------|--------|--------|
|1       |25      |25      |100     |
|--------|--------|--------|--------|
|2       |28      |28      |100     |
|--------|--------|--------|--------|
|3       |19      |19      |100     |
|--------|--------|--------|--------|
|4       |28      |28      |100     |
|--------|--------|--------|--------|
|Totals  |100     |100     |100     |
|--------|--------|--------|--------|
</pre>
<h4>Learning Curve, 100 batches, batch size = 1, learning rate = .001, momentum = 0.5, 3 hidden layers, 15 features per layer</h4>
<img width="637" height="553" alt="image" src="https://github.com/user-attachments/assets/f1fcb149-e5d0-4fe6-a042-e24362808a51" />
<pre>
C:\Users\Thoma\eclipse-workspace\PyTorchTanhMSE\classify>linear_tanh_mse.py 100 1 .001 .5 2 20
Using cpu device
Model: NeuralNetwork(
  (linear_tanh_stack): Sequential(
    (0): Linear(in_features=10, out_features=20, bias=True)
    (1): Tanh()
    (2): Linear(in_features=20, out_features=20, bias=True)
    (3): Tanh()
    (4): Linear(in_features=20, out_features=2, bias=True)
  )
)
Display the class distributions
Begin training the model: 2026-12-01 10:41:08.504849
**************************************************
**************************************************

Done training: 2026-12-01 10:41:11.652066
Elapsed time: 0:00:03.147217
Display the Mean Square Error Loss
Saved PyTorch Model State to data\linearTanhMSE.pth
Begin testing the model: 2026-12-01 10:45:20.399107

Done testing.  2026-12-01 10:45:20.409059
Elapsed time: 0:00:00.009952 Test Results:
|--------|--------|--------|--------|
|Class   |Count   |Correct |%Correct|
|--------|--------|--------|--------|
|1       |27      |27      |100     |
|--------|--------|--------|--------|
|2       |22      |22      |100     |
|--------|--------|--------|--------|
|3       |29      |29      |100     |
|--------|--------|--------|--------|
|4       |22      |22      |100     |
|--------|--------|--------|--------|
|Totals  |100     |100     |100     |
|--------|--------|--------|--------|
</pre>
<h4>Learning Curve, 100 batches, batch size = 1, learning rate = .001, momentum = 0.5, 2 hidden layers, 20 features per layer</h4>
<img width="635" height="551" alt="image" src="https://github.com/user-attachments/assets/d42227f0-73c2-40d8-8ed9-d7b9f735f7e6" />




