## En resumen

El paradigma de facto era  pre-entrenar grandes modelos del lenguaje y hacer ajuste fino (*fine-tunning*) para adaptarlos a dominios particulares. Mientras mas crecen los modelos pre-entrenados, hacer *full fine-tuning,* comienza a ser inviable. Por ejemplo, hacer ajuste fino de GPT3 175B implicaría modificar todos los pesos del modelo (esto por si mismo es muy pesado). Además se tendría que cargar cada modelo especializado lo que hace esto todavía menos viable.

Una solución es la propuesta en este trabajo llamada ***Lo****w **R**ank **A**daptation* (LoRA), que congela la mayoría de los pesos del modelo ($W$) e inyecta matrices entrenables descomponibles ($\Delta W=BA$) en cada capa de la arquitectura transformers. Esto reduce enormemente la cantidad de parámetros a entrenar. Por ejemplo, LoRA puede reducir el proceso de ajuste fino de GPT 3 175B 10k veces.

Ademá, LoRA obtiene mejores resultados que modelos *full finetuneados* como RoBERTa, DeBERTa, GPT-2 y GPT-3 a pesar de tener menos parámetros entrenables, higher training trhoughput y no agrega latencia adicional en la inferencia.

## Intro 

- fine tuning como mecanismo para adaptar modelos a tareas específicas
- La desventaja es que el modelo resultante es del mismo tamaño que el original
- Entre mas grandes los modelos más insotenible es estar finetuneando
  - Hemos visto que la tendencia es hacía hacer más grandes los modelos

### ¿Cómo lidamos con esto?

- Se han propuesto técnicas para solo entrenar y cargar un número pequeño de parámetros dependiendo de la tarea especifica
- Las técnicas existentes tenian problemas como agregar latencia en la inferencia o reducian la longitud usable del modelo. 
  - Tambien, los modelos ajustados de esta manera tendian a no superar los *baselines* 
  - Situación donde escogias entre calidad o eficiencia

## LoRA

### Inspiración

- Se inspiraron de un concepto llamado *low intrisinc dimension* 
- LLMs están masivamente *over-parametrized* (cientos de millones de parametros)
-  No se necesitan modificar todos esos grados de libertad para hacer que el modelo se adapte a una tarea particular. La solución optima está en un subespacio más pequeño 

### En hombros de gigantes

- Li et al. (2018a); : tomaron redes neuronales grandes y restringieron su entrenamiento a un subespacio limitado de variables aleatorias. Demostraron que el modelo puede resolver el problema y acercarse bastante al rendimeinto del entrenamiento completo
- Aghajanyan et al. (2020): Aplicaron esta idea a *fine-tuning* de modelos preentrenados. Descubrieron que entre mejor sea el modelo pre-entrenado se reduce drásticamente la *intrinsic dimension.* Esto es que se necesitan menos parámetros a ajustar para que el modelo se adapte a nuevas tareas.

### *Intrinsic d → Intrisinc r*

- Restringir el espacio en modelos grande es computacionalmente costoso
- Los autores toman la idea del espacio global pero lo acotan al nivel de cada matríx de pesos individual en el mecanismo de self-attention
- La hipotesis es que la propiedad de los modelos que indica que los parametros globales pueden optimizarse a un subespacio de baja dimensión se cumple tambien de forma local  en cada matriz del transformer.
- El *rank* de una matriz es el número de filas o columnas linealmente independintes\*
- Esto es que aunque $\Delta W$ tenga millones de entradas, casi todas son redundantes. Adaptar un modelo a una tarea nueva solo requiere modificar unas cuantas direcciones (r pequeño)

### Ventajas de LoRA

- Reutilizar modelos pre-entrenaods y crear pequeños modulos LoRA para diferentes tareas.
  - Se pueden intercambiar estos modulos (matrices A y B) para atacar diferentes tareas
- Entrenamientos mas eficientes y en hardware más modesto (tres veces menos recursos)
  - Esto ya que solo se entrenan las matrices pequeñas
- El diseño lineal permite mezclar las matrices entrenables con los pesos congelados para evitar agregar latencia en la inferencia
- LoRA puede combinarse con otros métodos de ajuste fino como *prefix-tuning* (?)

## Otras soluciones para adaptación

- **adapters:** Agregan latencia en la inferencia porque se agregan de forma secuencial en el flujo del transfomer. Esto es, aumenta la profundidad de la red (mas deep el deep learning)
- **prefix-tuning:** dificil de optimizar, sensible al *learning rate*, el rendimiento no es monotono creciente con el numero de parametros, reduce la secuencia de entrada efectiva

## LoRA II (ahora es personal)

De los pesos pre-entrenados de un modelo $W_0 \in \mathbb{R}^{d\times k}$ se restringe la adaptación (*Adaptation*) con una representación descompuesta de bajo rango (*low-rank*):

$$
W_0 + \Delta W = W_0 + BA
$$

Donde:

- $B \in \mathbb{R}^{d\times r}$
- $A \in \mathbb{R}^{r\times k}$
- $r << min(d,k)$

![image.png](.attachments.161470/image.png)

### Una generalización del *full fine-tunning*

- LoRA no require la actualización de todas las matrices de pesos y bias durante la daptación
- Si se aplicará LoRA a todas las matrices de pesos con r igual a las dimensiones de las matrices se estaría recuperando la expresividad de un *full fine-tunning* .
- los otros metodos no tienen esta capacidad

### No latencia adicional

- Cuando se haga *deploy* de un modelo en producción se puede computar $W=W_0 + BA$
- Si se necesita cambiar a otra tarea se puede recuperar $W_0$ realizando una simple resta. despues se pueden sumar otras $B'A'$

### Apliación de LoRA en Transformers

- Recordemos que en la arquitectura transformer tenemos 4 matrices: $W_q, W_k, W_v, W_o$ más las redes del final *MLP*
- Limitaron las adaptaciones en los experimentos a los pesos de atención
- Redujeron significativamente la cantidad de hardware necesario. Para GPT-3 175B
  - VRAM de 1.2TB → 350Gb
  - Checkpoint de 350Gb → 35Mb
  - Aumenta la velocidad de entrenamiento

## Experimentos

![image (2).png](.attachments.161470/image%20%282%29.png)

![image (3).png](.attachments.161470/image%20%283%29.png)

![image (5).png](.attachments.161470/image%20%285%29.png)

![image (4).png](.attachments.161470/image%20%284%29.png)

## *Low-rank* updates: crash course

1. ¿Que subconjunto de mátrices en un transformer pre-entrenado hay que adaptar?
2. ¿La matriz $\Delta W$ realmente tiene tantas filas/columnas redundantes?
3. ¿Cómo se relacionan $\Delta W$ y $W$? ¿Esta fuertemente correlacionadas? ¿Que tan grande es la primera con respecto a la segunda?

Nunca lo sabremos porque no entendi esta parte :p 

TODO: meme

## Conclusiones

- LoRA es un método de adaptación eficiente que baja la cantidad de hardware necesario para aprovechar modelos pre-entrenados
  - Sin penalizar rendimiento, altencia o secuencias de entrada
- Se pueden cambiar las tareas a resolver en caliente y rapidito
  - Esto es muy chido para el corpo 🤑 

### Future work

- Se puede combinar con otros metodos de adaptación y chance se obtiene mejores resultados
- Su diseño hace que se pueda interpretar mejor (para quien sepa algebra lineal)/
- Todavía no se sabía sistemáticamente a que matrices aplicar LoRA. Más muevele hasta que jale™