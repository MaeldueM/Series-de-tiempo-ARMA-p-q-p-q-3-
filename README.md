El proyecto esta enteramente realizado en FINAL.py

Se necesitan las librerias: 
tkinter (para hacer la ventana y el motor grafico del programa)
matplotlib (para hacer las graficas de las series de tiempo)  
scipy (libreria que tiene recursos de estadistica, en el programa se utilizo la funcion que necesita box o alpha para la normalizacion de los datos)
numpy (para manejar las series de tiempo como matrices, asi como apartado de matrices)
pandas (para obtener, manejar y exportar archivos de series de tiempo)

El programa consta de funciones, todas son para el funcionamiento de la interfaz grafica a excepción de "pipeline", función que se basa enteramente en la versión preliminar del proyecto "ARMA.py". 

pipeline(G,p,q,h,elec,t)

G    - serie de tiempo cargada
p    - modelo AR(p)
q    - modelo MA(q)
elec - selección de modelo elec=1 realiza "h" datos de prediccion a futuro de la serie cargada, elec=2 realiza "t" series de tiempo sinteticas

Entonces es mejor explicar el programa ARMA.py

FUNCIONES:
Se tienen funciones enteramente de estadistica, las cuales reciben una serie de tiempo en el formato de lista y posteriormente se obtiene resultado diferente dependiendo de la funcion: media, varianza, autocovarianza, varianza, curtosis.
La funcion de doble potencia tiene de entrada la funcion normalizada y despues esta funcion calcula el mejor delta para que al hacer la doble potencia sobre la serie normalizada, el resultado sera una serie normalizada de curtosis 3. 
La funcion MA, tiene de entrada la serie de errores y "q", con lo visto en clase el programa calcula de forma iterada los thetas para el modelo ARMA

INTERACCION CON EL USUARIO:
Se pide el tipo de modelo al usuario "p" y "q" con valores maximos de 3 cada uno y el modelo p=0 no existe.

NORMALIZACION:
Se obtiene la normalizacion de la serie original con "stats.boxcox()", ademas del valor lamda que hace posible esta normalización, posteriormente con la funcion "doble_potencia" se obtiene delta para hacer la serie con curtosis 3. 

AUTOVARIANZAS
Se obtienen la varianza de la serie ademas de la media para hacer las autocovarianzas y los coeficientes de autocovarianzas. 
En el ciclo se va realizanda cada tipo de autocovarianzas de 0 a n (donde n es la cantidad de datos de la serie). Cada valor de autocovarianza y coeficiente de autocovarianza se van guardando en el arreglo resultados, ademas en este arreglo se guardan las franjas de la autocovarianza. 
Posteriormente se grafican los coeficientes de autocovarianza, junto con las franjas. 

OBTENCION DE AR(p):
Dependiendo del "p" ingresado se hace el proceso correspondiente para obtener "p" phis, usando el metodo de Cramer. 

SERIE DE ALEATOREOS:
Ya obtenido el modelo AR(p) se usa para obtener la serie de errores. El modelo AR(2) obtiene la siguiente ecuacion: z_{t} = phi1*z_{t-1} + phi2*z_{t-2} + e_{t}. Entonces se hace el despeje y se obtiene el error: e_{t}=z_{t} - phi1*z_{t-1} - phi2*z_{t-2}. si algun z_{t-1} o z_{t-2} no existen entonces
 e_{t}=z_{t}.

OBTENCION DEL MODELO MA(q):
Con la serie de aleatoreos su usan las ecuaciones de Yule-Walker para realizar el proceso iterativo y obtener los thetas. 

INTERACCION DEL USUARIO:
Se pide al usuario que con el modelo obtenido que piensa hacer: prediccion o series sinteticas. 

PREDICCION:
Se pide la cantidad a datos a futuro que se piensa simular, posterioermente se calculan dichos datos a futuro, la manera de calcularlos es aplicando la ecuacion del ARMA(p,q)
z_{t+1}=phi_1*z{t} + ... + phi_p*z{t-(p-1)} + e_{t+1} + theta_1*e_{t} + ... + theta_q*e_{t-(q-1)}

Donde e_{t+1}=w*s_E    un numero aleatoreo sacada de la multiplicación de un numero aleatorio sacado por Box-Muller y la desviacion estandar de la serie de aleatoreos obtenida anteriormente. 
Se usa la funcion "np.dot" que es justo la ecuacion de arriba, un producto punto de los thetas con los ultimos q datos de la serie de aleatoreos y un producto punto de los phis con los ultimos p datos de la serie de tiempo normalizada y con curtosis 3. 

SERIES SINTETICAS
Se agarra los primeros valores de la serie original, la cantidad depende de p y q, posteriormente se corre el modelo como el de la predicción hasta obtener n datos y para. A si reiteradamente hasta hacer la cantidad N de series sinteticas que el usuario solicito. 

DESNORMALIZACION

Posteriormente se desnormalizan todas las series sinteticas o la serie inicial con el pronostico agregado, con el metodo visto en clase, al final si el usuario solicito una predicción, se mostrara en pantalla la serie original junto con la predicción. 
Si el usuairo solicito series sinteticas, se creara un archivo .csv que contiene por columnas las diferentes series sinteticas. 



